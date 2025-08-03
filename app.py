import os
import json
import time
import requests
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Gemini API configuration
# IMPORTANT: Leave apiKey as an empty string. The Canvas environment will inject it at runtime.
API_KEY = ""
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key="

def call_gemini_api(prompt):
    """
    Calls the Gemini API with the given prompt and handles exponential backoff.
    """
    chat_history = []
    chat_history.append({"role": "user", "parts": [{"text": prompt}]})

    payload = {
        "contents": chat_history,
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "summary": {"type": "STRING"},
                    "action_items": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "item": {"type": "STRING"},
                                "responsible": {"type": "STRING"},
                                "deadline": {"type": "STRING"}
                            },
                            "required": ["item"]
                        }
                    },
                    "decisions": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    }
                },
                "required": ["summary", "action_items", "decisions"]
            }
        }
    }

    headers = {'Content-Type': 'application/json'}
    
    retries = 0
    max_retries = 5
    while retries < max_retries:
        try:
            response = requests.post(API_URL + API_KEY, headers=headers, data=json.dumps(payload))
            response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
            result = response.json()

            if result.get('candidates') and result['candidates'][0].get('content') and \
               result['candidates'][0]['content'].get('parts') and \
               result['candidates'][0]['content']['parts'][0].get('text'):
                
                json_text = result['candidates'][0]['content']['parts'][0]['text']
                # The API might return JSON as a string, so parse it
                try:
                    parsed_json = json.loads(json_text)
                    return parsed_json
                except json.JSONDecodeError:
                    print(f"Error decoding JSON from LLM response: {json_text}")
                    return {"error": "Invalid JSON response from AI."}
            else:
                print(f"Unexpected LLM response structure: {result}")
                return {"error": "Unexpected AI response structure."}

        except requests.exceptions.RequestException as e:
            print(f"API request failed (attempt {retries + 1}/{max_retries}): {e}")
            retries += 1
            time.sleep(2 ** retries) # Exponential backoff
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            return {"error": f"An unexpected error occurred: {e}"}
    
    return {"error": "Failed to get response from AI after multiple retries."}


@app.route('/', methods=['GET', 'POST'])
def index():
    summary_data = None
    error_message = None

    if request.method == 'POST':
        meeting_transcript = request.form.get('meeting_transcript')
        if meeting_transcript:
            prompt = f"""
            You are an AI assistant specialized in analyzing meeting transcripts.
            Your task is to:
            1.  Provide a concise summary of the meeting.
            2.  Identify and list all action items, including who is responsible (if mentioned) and any deadlines (if mentioned). If a responsible person or deadline is not explicitly mentioned, leave the field as an empty string.
            3.  Identify and list all key decisions made.

            Format your response as a JSON object with the following keys:
            {{
              "summary": "string",
              "action_items": [
                {{"item": "string", "responsible": "string (optional)", "deadline": "string (optional)"}}
              ],
              "decisions": ["string"]
            }}

            If no action items or decisions are found, the respective arrays should be empty.

            Meeting Transcript:
            {meeting_transcript}
            """
            
            # Call the Gemini API
            response_data = call_gemini_api(prompt)

            if response_data and not response_data.get("error"):
                summary_data = response_data
            else:
                error_message = response_data.get("error", "An unknown error occurred with the AI.")
        else:
            error_message = "Please paste the meeting transcript to get insights."

    return render_template('index.html', summary_data=summary_data, error_message=error_message)

if __name__ == '__main__':
    app.run(debug=True)
