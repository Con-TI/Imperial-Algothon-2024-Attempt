// ==UserScript==
// @name         Auto-fill Google Form
// @namespace    http://tampermonkey.net/
// @version      1.0
// @description  Automatically fills out a Google Form every 19 minutes.
// @author       You
// @match        https://docs.google.com/forms/*
// @grant        GM_xmlhttpRequest
// @grant        GM_setValue
// @grant        GM_getValue
// @require      [REDACTED]
// ==/UserScript==

(function () {
    'use strict';

    // Function to fill the form
    function fillForm() {
        const url = 'http://127.0.0.1:5000/';
        GM_xmlhttpRequest({
            method: 'GET',
            url: url,
            onload: (response) => {
                if (response.status === 200) {
                    const fileContent = response.responseText;
                    const previousValue = GM_getValue('prevContent', '');

                    // Log the content to the console
                    console.log('File content:', fileContent);
                    GM_setValue('prevContent', fileContent);
                    // Use the content in an input field dynamically
                    const textareaXPath =
                          '/html/body/div/div[2]/form/div[2]/div/div[2]/div[2]/div/div/div[2]/div/div[1]/div[2]/textarea';
                    const textarea = document.evaluate(
                        textareaXPath,
                        document,
                        null,
                        XPathResult.FIRST_ORDERED_NODE_TYPE,
                        null
                    ).singleNodeValue;
                    if (previousValue !== fileContent){
                        if (textarea) {
                            textarea.value = fileContent;
                            textarea.dispatchEvent(new Event('input', { bubbles: true }));
                            console.log('Response entered.');
                        }
                    }

                } else {
                    console.error('Failed to fetch file. Status:', response.status);
                }
            },
            onerror: (error) => {
                console.error('Error loading file:', error);
            },
        });

        const checkbox = document.querySelector('div[role="checkbox"][aria-label*="Record [REDACTED]"]');
        if (checkbox) {
            checkbox.scrollIntoView();
            checkbox.click();
        };


        setTimeout(() => {
                    // Click the submit button
                    const submitXPath = '/html/body/div/div[2]/form/div[2]/div/div[3]/div[1]/div[1]/div';
                    const submitButton = document.evaluate(
                        submitXPath,
                        document,
                        null,
                        XPathResult.FIRST_ORDERED_NODE_TYPE,
                        null
                    ).singleNodeValue;
                    if (submitButton) {
                        submitButton.click();
                        console.log('Form submitted.');
                    } else {
                        console.error('Submit button not found.');
                    }
                }, 3000);

        setTimeout(() => {
            const anotherResponseButton = document.querySelector('a[href*="https://docs.google.com/forms/u/0/d/e/1FAIpQLSeUYMkI5ce18RL2aF5C8I7mPxF7haH23VEVz7PQrvz0Do0NrQ/viewform?usp=form_confirm"]');
            if (anotherResponseButton){
                anotherResponseButton.click()
            }
        }, 3000);
    }


    // Set the interval to 19 minutes (19 * 60 * 1000 ms)
    setInterval(fillForm, 1 * 3 * 1000);
    // Fill the form immediately on load
    fillForm();

})();