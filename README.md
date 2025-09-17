# Interview Preparation Assistant

An AI-powered tool to help you prepare for job interviews by generating tailored questions based on your resume and job description, evaluating your answers, and providing comprehensive feedback.

## Features

- Upload your resume (PDF, DOCX, or TXT format)
- Enter job description
- Generate tailored interview questions based on both resume and job description
- Answer questions using voice (with Whisper speech recognition) or text input
- Get detailed evaluation of each answer
- Receive suggested improvements for each answer
- Get a comprehensive assessment of your interview performance
- Save interview results for later review

## Requirements

- Python 3.8+
- Ollama running locally with llama3.2 model
- Dependencies listed in requirements.txt

## Installation

1. Clone this repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Make sure Ollama is running with the llama3.2 model:
   ```
   ollama pull llama3.2:latest
   ollama run llama3.2:latest
   ```

## Usage

1. Run the application:
   ```
   python main.py
   ```

2. Follow the on-screen instructions:
   - Use 'j' to enter the job description
   - Use 'u' to upload your resume
   - Use 'g' to generate interview questions
   - Use 'a' to start voice recording for your answer
   - Use 's' to stop recording and evaluate your answer
   - Use 't' to type your answer instead of speaking
   - Use 'v' to view all questions and answers
   - Use 'r' to show interview results and assessment
   - Use 'd' to save interview transcript
   - Use 'q' to exit

## How It Works

1. The application analyzes your resume and the job description to generate relevant interview questions
2. You can answer these questions using voice (with real-time transcription) or text input
3. Each answer is evaluated based on relevance, completeness, and alignment with the job requirements
4. You receive immediate feedback on each answer, including strengths, areas for improvement, and a suggested better answer
5. After completing all questions, you get a comprehensive assessment of your interview performance

## License

MIT