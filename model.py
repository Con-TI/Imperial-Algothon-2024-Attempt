from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
import re
import cryptpandas as crp
import torch
import torch.nn as nn
import torch
import numpy as np
import pandas as pd
import torch.optim as optim
from tqdm import tqdm
from decimal import *
import json
import time

last_slack = "[REDACTED]"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#Model
class MDNDecisionMaker(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, dropout_prob):
        super().__init__()
        self.hidden = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout_prob
        self.feed_forward_network = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, self.hidden),
            nn.SiLU(),
            nn.Dropout(p=0.3),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Dropout(p=0.3),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Dropout(p=0.3),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.BatchNorm1d(self.hidden)
        ).double()
        self.mean_network = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, out_dim)
        ).double()
        self.cholesky_nondiag_sigmas_network = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, out_dim * out_dim),
        ).double()
        self.cholesky_diag_sigmas_network = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, out_dim)
        ).double()
        self.bceloss = nn.BCELoss()

    def forward(self, x, return_covariance=False):
        parameters = self.feed_forward_network(x.double())
        means = self.mean_network(parameters)
        cholesky_lower_triangular = torch.tril(self.cholesky_nondiag_sigmas_network(parameters).view(-1, self.out_dim, self.out_dim), diagonal=-1)
        cholesky_diag = torch.diag_embed(torch.exp(self.cholesky_diag_sigmas_network(parameters)).view(-1, self.out_dim))
        cholesky_sigmas = cholesky_diag + cholesky_lower_triangular
        if return_covariance:
            covariances = torch.bmm(cholesky_sigmas, torch.transpose(cholesky_sigmas, 1, 2))
            return means, covariances
        return means, cholesky_sigmas

    def liklihood_loss(self, means, cholesky_covariances, samples):
        batch_dim = samples.size()[0]
        means = means.double()
        samples = samples.double()
        cholesky_covariances = cholesky_covariances.double()
        log_probs = -1 / 2 * torch.bmm((samples - means).view(batch_dim, 1, self.out_dim),
                                      torch.cholesky_solve((samples - means).view(batch_dim, self.out_dim, 1), cholesky_covariances)).view(-1, 1) \
                    - torch.log(torch.diagonal(cholesky_covariances, dim1=-2, dim2=-1)).sum(dim=1, keepdim=True) \
                    - self.out_dim / 2 * 1.83787706641
        log_liklihood = log_probs.sum(dim=0) / batch_dim
        return -log_liklihood

def train_mdn_for_each_strategy(df):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_strategies = df.shape[1]

    all_mus = []
    all_sigmas = []

    for i in range(num_strategies):
        
        print(f"Processing strategy {i + 1}/{num_strategies}")
        # Extract the time series for the strategy
        strategy_data = df.iloc[:, i].values
        strategy_data = torch.tensor(strategy_data, device=device).view(-1, 1).float()  # Shape (3374, 1)

        # Split data into train and test (70% for train, 30% for test)
        train_size = int(0.7 * len(strategy_data))  # 70% for training
        x_train = strategy_data[:train_size-1]  # Input: All except last value for train
        y_train = strategy_data[1:train_size]   # Output: All except first value for train
        x_test = strategy_data[train_size:-1]   # Input: All except last value for test
        y_test = strategy_data[train_size+1:]   # Output: All except first value for test

        # Initialize the model
        model = MDNDecisionMaker(in_dim=1, out_dim=1, hidden_dim=64, dropout_prob=0.2).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # Train the model
        num_epochs = 1400
        for epoch in range(num_epochs):
            model.train()
            optimizer.zero_grad()

            # Forward pass
            means, cholesky_sigmas = model(x_train)

            # Calculate loss
            loss = model.liklihood_loss(means, cholesky_sigmas, y_train)
            
            # Backpropagation
            loss.backward()
            optimizer.step()

            if epoch % 100 == 0:
                print(f"Strategy {i}, Epoch {epoch}/{num_epochs}, Loss: {loss.item():.4f}")

        # After training, collect the model's parameters for this strategy
        # Generate predictions using the trained model
        model.eval()
        with torch.no_grad():
            predicted_means, _ = model(x_test)  # Generate predictions for the test set

        # Store predicted means and covariances for this strategy
        all_mus.append(predicted_means.cpu().numpy())  # Collect predicted means
        all_sigmas.append(_)
        torch.save(model.state_dict(), f'models_store/mdn_model_{i}.pth')
        print("Model saved.")

    return all_mus, all_sigmas

def load_mdn_model(model, model_path):
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model

def predict_future_increase(models, cumulative_returns, num_steps=100):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    predictions = {}

    for i, model in enumerate(models):
        model.eval()
        
        start_value = torch.tensor(cumulative_returns.iloc[:, i].values[-1:], device=device).view(1, 1).float()
        
        with torch.no_grad():
            current_input = start_value
            for _ in range(num_steps):
                means, _ = model(current_input)
                current_input = means.view(1, 1)
            end_value = current_input.item()

        cumulative_increase = (end_value - start_value.item())/start_value.item()
    
        historical_returns = cumulative_returns.iloc[:, i].values
        variance = historical_returns.var()

        predictions[i] = {'cumulative_increase': cumulative_increase, 'variance': variance}

    # Sort strategies by cumulative increase in descending order
    sorted_predictions = dict(sorted(predictions.items(), key=lambda item: item[1]['cumulative_increase'], reverse=True))
    
    return sorted_predictions

# Function to grab last slack message
def get_recent_code_slack():
    slack_token = "[REDACTED]"
    channel_id = "[REDACTED]"
    pattern = r"Data has just been released .* the passcode is .*\. Please make a forecast\."
    client = WebClient(token=slack_token)
    try:
        response = client.conversations_history(channel=channel_id, limit=100)
        messages = response['messages']
    except SlackApiError as e:
        print(f"Error fetching conversation history: {e.response['error']}")
        return []
    
    filtered = []
    for message in messages:
        if message['user'] == '[REDACTED]':
            match = re.search(pattern, message['text'])
            if match:
                filtered.append(match)
    file_name = filtered[0].group(0).split()[5][1:-1]
    passcode = filtered[0].group(0).split()[9][1:-2]
    return file_name, passcode

# Dictionary submission format
def dict_to_submission(dictionary):
    # dictionary in format {"strat_n" : num} 
    series = pd.Series(dictionary)
    while (Decimal(not(1.0-1e10<abs(series).sum()) and abs(series).sum()<1.0)) or (abs(series)>0.1).any():
        series = series/abs(series).sum()
        series = series.clip(-0.1,0.1)
    series = round(series,4)
    series_sum = abs(series.iloc[:-1]).sum()
    series.iloc[-1] = round(1-series_sum,4)
    print(series_sum+series.iloc[-1])
    dictionary = series.to_dict()
    dictionary['team_name'] = "The Gardeners"
    dictionary['passcode'] = 'qazwsxedc'
    return dictionary

def run():
    global last_slack
    path, passcode = get_recent_code_slack()
    if path == last_slack:
        return 0
    else:
        last_slack = path
    
    file_name = f'data/{path}'

    decrypted_df = crp.read_encrypted(path=file_name, password=passcode)

    for col in decrypted_df.columns:
        decrypted_df[col] = decrypted_df[col].clip(decrypted_df[col].median(axis=0) - 20, decrypted_df[col].median(axis=0) + 20)
    decrypted_df = decrypted_df-decrypted_df.mean(axis=0)
    decrypted_df = decrypted_df.replace(np.nan, 0)
    cleaned_df = decrypted_df.dropna()
    cumulative_returns = ((100 + cleaned_df)/100).cumprod()    
    last_200 = cleaned_df.tail(200)
    variances = last_200.var(axis=0)
    sorted_columns = variances.sort_values().head(30).index
    least_variance_df = cumulative_returns[sorted_columns]
    all_mus, all_sigmas = train_mdn_for_each_strategy(least_variance_df)
    
    num_strategies = least_variance_df.shape[1]
    rmse_list = []

    for i in range(num_strategies):
        strategy_cumulative_returns = least_variance_df.iloc[:, i]
        predicted_means = all_mus[i].flatten()
        
        start_idx = int(0.7 * least_variance_df.shape[0])
        end_idx = len(strategy_cumulative_returns)
        
        actual_test_returns = strategy_cumulative_returns[start_idx+1:end_idx].values
        rmse = np.sqrt(np.mean((predicted_means - actual_test_returns) ** 2))
        rmse_list.append(rmse)
    
    rmse_df = pd.DataFrame(rmse_list, columns=["RMSE"], index=[f"Strategy {i+1}" for i in range(num_strategies)])
    models = [MDNDecisionMaker(in_dim=1, out_dim=1, hidden_dim=64, dropout_prob=0.3).to(device) for _ in range(rmse_df.shape[0])]
    models = [load_mdn_model(models[i], f'models_store/mdn_model_{i}.pth') for i in range(rmse_df.shape[0])]

    top_strategies = predict_future_increase(models, least_variance_df, num_steps=50)

    print("Top strategies with the highest predicted increases over the next 50 timesteps, including variance:")
    for strategy, data in top_strategies.items():
        print(f"Strategy {strategy}: Cumulative Increase: {data['cumulative_increase']}, Variance: {data['variance']}")

    cumulative_signs = np.sign(np.array([v['cumulative_increase'] for v in top_strategies.values()]))
    cumulative_increases = np.array([v['cumulative_increase'] for v in top_strategies.values()])
    variances = np.array([v['variance'] for v in top_strategies.values()])

    rmse_values = np.array([rmse_df.loc[f"Strategy {i+1}", "RMSE"] for i in range(len(top_strategies))])
    cumulative_increase_weights = np.abs(cumulative_increases) / np.abs(cumulative_increases).sum()

    inverse_variance_weights = 1 / variances
    inverse_variance_weights /= inverse_variance_weights.sum()

    inverse_rmse_weights = 1 / rmse_values**2
    inverse_rmse_weights /= inverse_rmse_weights.sum()

    combined_weights = (cumulative_increase_weights + inverse_rmse_weights) / 2
    combined_weights /= combined_weights.sum()

    weights_dict = {i: weight for i, weight in zip(top_strategies.keys(), combined_weights)}

    for i, sign in zip(weights_dict.keys(), cumulative_signs):
        weights_dict[i] *= sign
        
    print("Assigned weights for each strategy:")
    sum = 0
    for strategy, weight in weights_dict.items():
        print(f"Strategy {strategy}: Weight = {weight}")
        sum += np.abs(weight)

    print(sum)
    
    weights_dict
    new_dict = {f"strat_{key}" : weights_dict[key] for key in weights_dict}
    new_dict = dict_to_submission(new_dict)
    with open("file.txt",'w') as file:
        json.dump(new_dict,file)
        
while True:
    run()
    print(1)
    time.sleep(10)