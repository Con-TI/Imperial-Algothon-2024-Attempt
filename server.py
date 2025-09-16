from flask import Flask, Response
import os
from multiprocessing import Process

app = Flask(__name__)

@app.route('/')
def index():
    with open('file.txt', 'r') as file:
            content = file.read()
        # Return the file content as plain text
    return Response(content, mimetype='text/plain')
    
def run_flask():
    app.run(debug=True, use_reloader=False)
    
def run_other_script():
    import model

if __name__ == '__main__':
    flask_process = Process(target=run_flask)
    script_process = Process(target=run_other_script)
    flask_process.start()
    script_process.start()