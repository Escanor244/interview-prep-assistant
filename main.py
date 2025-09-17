import pyaudio
import wave
import threading
import queue
import time
import requests
import json
from faster_whisper import WhisperModel
import numpy as np
import os
import ollama
import PyPDF2
import re
import librosa
from io import BytesIO
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class InterviewPrepAssistant:
    def __init__(self, whisper_model="base", ollama_model="llama3.2:latest", ollama_url="http://localhost:11434"):
        # Application name
        self.app_name = "Interview Preparation Assistant"
        # Audio settings for live processing
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000
        self.CHUNK_DURATION = 2  # Process every 2 seconds for live transcription
        
        # Initialize Whisper
        print(f"🚀 Loading Whisper model: {whisper_model}")
        try:
            self.whisper_model = WhisperModel(whisper_model, device="cuda", compute_type="float16")
            print("✅ Whisper running on GPU")
        except:
            self.whisper_model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
            print("✅ Whisper running on CPU")
        
        # Ollama settings
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        
        # Test Ollama connection
        self.test_ollama_connection()
        
        # Recording state
        self.is_recording = False
        self.is_running = True
        self.audio_queue = queue.Queue()
        self.audio = pyaudio.PyAudio()
        self.stream = None
        
        # Live transcription
        self.current_session_text = ""
        self.session_count = 0
        self.all_sessions = []
        self.transcription_confidence = 0.0  # Track confidence of transcription
        
        # Interview prep specific
        self.job_description = ""
        self.resume_text = ""
        self.generated_questions = []
        self.current_question_index = -1
        self.answers = []
        self.evaluations = []
        self.skills_rating = {}
        
        # Threading
        self.record_thread = None
        self.transcribe_thread = None
    
    def test_ollama_connection(self):
        """Test connection to Ollama and verify model availability"""
        try:
            # Test with ollama library
            response = ollama.generate(model=self.ollama_model, prompt="Hello", options={"num_predict": 5})
            print(f"✅ Ollama connected successfully with {self.ollama_model}")
        except Exception as e:
            print(f"❌ Ollama connection failed: {e}")
            print(f"💡 Make sure Ollama is running and {self.ollama_model} is available")
            print("   Run: ollama pull llama3.2:latest")
            
    def set_job_description(self):
        """Get job description from user"""
        print("\n📋 Please enter the job description (press Enter twice when finished):")
        print("=" * 50)
        
        # Collect lines until empty line is entered
        lines = []
        while True:
            line = input()
            if not line.strip():
                break
            lines.append(line)
        
        if not lines:
            print("⚠️ No job description entered")
            return False
            
        # Join lines and store
        self.job_description = "\n".join(lines)
        print(f"✅ Job description saved ({len(self.job_description)} characters)")
        return True
        
    def upload_resume(self):
        """Upload and parse resume"""
        print("\n📄 Please enter the path to your resume file (PDF, DOCX, or TXT):")
        file_path = input().strip()
        
        if not file_path:
            print("⚠️ No file path provided")
            return False
            
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return False
            
        try:
            # Extract text based on file type
            if file_path.lower().endswith('.pdf'):
                self.resume_text = self._extract_text_from_pdf(file_path)
            elif file_path.lower().endswith('.docx'):
                self.resume_text = self._extract_text_from_docx(file_path)
            elif file_path.lower().endswith('.txt'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    self.resume_text = f.read()
            else:
                print("❌ Unsupported file format. Please use PDF, DOCX, or TXT.")
                return False
                
            print(f"✅ Resume uploaded and parsed ({len(self.resume_text)} characters)")
            return True
            
        except Exception as e:
            print(f"❌ Error parsing resume: {e}")
            return False
            
    def _extract_text_from_pdf(self, file_path):
        """Extract text from PDF file"""
        text = ""
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text
        
    def _extract_text_from_docx(self, file_path):
        """Extract text from DOCX file"""
        doc = Document(file_path)
        text = []
        for para in doc.paragraphs:
            text.append(para.text)
        return '\n'.join(text)
        
    def generate_interview_questions(self):
        """Generate interview questions based on job description and resume"""
        if not self.job_description:
            print("❌ Please set job description first")
            return False
            
        if not self.resume_text:
            print("❌ Please upload resume first")
            return False
            
        try:
            print("🤖 Generating tailored interview questions...")
            
            prompt = f"""Generate 5 specific interview questions based on this job description and resume:  
            
JOB DESCRIPTION:
{self.job_description}

RESUME:
{self.resume_text}

Create questions that:
1. Test for specific skills mentioned in both the resume and job description
2. Probe for experience relevant to the job requirements
3. Assess cultural fit and soft skills
4. Challenge the candidate to demonstrate problem-solving abilities
5. Verify technical knowledge required for the position

Format each question as a numbered list with just the questions, no additional text."""
            
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt,
                options={
                    "temperature": 0.7,
                    "num_predict": 1000
                }
            )
            
            # Extract questions from response
            questions_text = response['response'].strip()
            
            # Parse numbered questions
            pattern = r'\d+\.\s+(.+?)(?=\n\d+\.|$)'  
            matches = re.findall(pattern, questions_text, re.DOTALL)
            
            if matches:
                self.generated_questions = [q.strip() for q in matches]
                print(f"✅ Generated {len(self.generated_questions)} interview questions")
                
                # Initialize answer and evaluation arrays
                self.answers = ["" for _ in range(len(self.generated_questions))]
                self.evaluations = ["" for _ in range(len(self.generated_questions))]
                
                # Display questions
                self._display_questions()
                return True
            else:
                print("❌ Failed to parse questions from response")
                return False
                
        except Exception as e:
            print(f"❌ Error generating questions: {e}")
            return False
            
    def _display_questions(self):
        """Display generated interview questions"""
        print("\n📋 GENERATED INTERVIEW QUESTIONS:")
        print("=" * 60)
        
        # Show only the current question or the first unanswered question
        if self.current_question_index == -1:
            # First time showing questions, just show the first one
            self.current_question_index = 0
            print(f"Q1: {self.generated_questions[0]}")
            print("\nUse 'a' to start answering with voice or 't' to type your answer.")
        else:
            # Show progress of all questions
            for i, question in enumerate(self.generated_questions):
                status = "✅" if self.answers[i] else "⏳"
                if i == self.current_question_index:
                    print(f"{status} Q{i+1}: {question} (CURRENT)")
                else:
                    print(f"{status} Q{i+1}: {question}")
            
        print("=" * 60)
        
    def start_recording(self):
        """Start live recording and transcription"""
        if self.is_recording:
            print("⚠️  Already recording!")
            return
        
        # Check if we have questions generated
        if not self.generated_questions:
            print("❌ Please generate interview questions first")
            return
            
        # Initialize reset flag
        self.should_reset = False
            
        # Move to next question if we've completed the current one
        if self.current_question_index < len(self.generated_questions) - 1 and \
           (self.current_question_index == -1 or self.answers[self.current_question_index]):
            self.current_question_index += 1
            
        # Display current question
        q_num = self.current_question_index + 1
        print(f"\n🎯 CURRENT QUESTION (Q{q_num}/{len(self.generated_questions)}):")
        print(f"{self.generated_questions[self.current_question_index]}")
            
        self.current_session_text = ""  # Reset current session
        self.is_recording = True
        
        # Start audio stream
        self.stream = self.audio.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            frames_per_buffer=self.CHUNK
        )
        
        # Start recording thread
        self.record_thread = threading.Thread(target=self._record_audio, daemon=True)
        self.record_thread.start()
        
        # Start live transcription thread
        self.transcribe_thread = threading.Thread(target=self._live_transcribe, daemon=True)
        self.transcribe_thread.start()
        
        print("🎤 VOICE INPUT STARTED!")
        print("📝 Your answer will be transcribed and evaluated...")
        print("💡 Press 'r' during recording to reset and start over")
        print("💡 Tips for better speech recognition:")
        print("  - Speak LOUDLY and clearly - this is the most important factor")
        print("  - Position yourself 4-8 inches from the microphone")
        print("  - Minimize background noise completely")
        print("  - Enunciate technical terms carefully and speak at a moderate pace")
        print("  - If you see random words appearing, you're speaking too quietly")
        print("  - If recognition is poor, try typing your answer with 't' instead")
        print("=" * 50)
        
    def _record_audio(self):
        """Continuously record audio in chunks"""
        frames_buffer = []
        frames_per_chunk = int(self.RATE / self.CHUNK * self.CHUNK_DURATION)
        
        while self.is_recording:
            try:
                # Check if reset was requested
                if hasattr(self, 'should_reset') and self.should_reset:
                    # Clear the audio queue
                    while not self.audio_queue.empty():
                        try:
                            self.audio_queue.get_nowait()
                        except:
                            pass
                    self.current_session_text = ""  # Reset current session text
                    print("\n🔄 Recording reset! Starting over...")
                    self.should_reset = False
                    continue
                
                # Collect frames for the chunk duration
                chunk_frames = []
                for _ in range(frames_per_chunk):
                    if not self.is_recording or (hasattr(self, 'should_reset') and self.should_reset):
                        break
                    data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                    chunk_frames.append(data)
                
                if chunk_frames and self.is_recording and not (hasattr(self, 'should_reset') and self.should_reset):
                    # Combine frames into audio chunk
                    audio_chunk = b''.join(chunk_frames)
                    self.audio_queue.put(audio_chunk)
                    
            except Exception as e:
                print(f"❌ Recording error: {e}")
                break
    
    def _live_transcribe(self):
        """Continuously transcribe audio chunks as they come in"""
        chunk_counter = 0
        
        while self.is_recording:
            try:
                # Check if reset was requested
                if hasattr(self, 'should_reset') and self.should_reset:
                    time.sleep(0.1)  # Small delay to avoid CPU spinning
                    continue
                    
                # Get audio chunk (with timeout)
                audio_chunk = self.audio_queue.get(timeout=0.5)
                chunk_counter += 1
                
                # Save chunk to temporary file
                temp_filename = f"temp_chunk_{chunk_counter}.wav"
                with wave.open(temp_filename, 'wb') as wf:
                    wf.setnchannels(self.CHANNELS)
                    wf.setsampwidth(self.audio.get_sample_size(self.FORMAT))
                    wf.setframerate(self.RATE)
                    wf.writeframes(audio_chunk)
                
                # Transcribe chunk
                chunk_text = self._transcribe_chunk(temp_filename)
                
                if chunk_text and len(chunk_text.strip()) > 2:
                    # Add to current session text
                    self.current_session_text += chunk_text + " "
                    
                    # Display live transcription
                    print(f"🎙️  YOU: {chunk_text}")
                
                # Cleanup temp file
                try:
                    os.remove(temp_filename)
                except:
                    pass
                    
            except queue.Empty:
                continue
            except Exception as e:
                if self.is_recording:  # Only show error if still recording
                    print(f"❌ Transcription error: {e}")
    
    def _transcribe_chunk(self, audio_file):
        """Transcribe a single audio chunk"""
        try:
            # Check audio volume before transcribing
            audio_data, sample_rate = librosa.load(audio_file, sr=None)
            rms_volume = np.sqrt(np.mean(audio_data**2))
            
            # If volume is too low, return empty to avoid random transcriptions
            if rms_volume < 0.01:  # Threshold for "too quiet"
                print("\n🔇 Speech volume too low. Please speak louder or move closer to the microphone.")
                return ""
            
            segments, info = self.whisper_model.transcribe(
                audio_file,
                beam_size=8,  # Increased for better accuracy with quiet speech
                language="en",
                condition_on_previous_text=True,  # Enable context from previous text
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=700,  # Increased to better filter background noise
                    threshold=0.5  # Higher threshold to filter out background noise
                ),
                initial_prompt="This is an interview answer about technical topics and job skills. The speaker is discussing professional experience and technical knowledge.",  # Enhanced context hint
                word_timestamps=True,  # Enable word-level timestamps
                temperature=0.0  # Reduce randomness in transcription
            )
            
            text = ""
            avg_confidence = 0.0
            segment_count = 0
            filtered_words = []
            
            # Process each segment with confidence filtering
            for segment in segments:
                if hasattr(segment, 'avg_logprob'):
                    # Convert log probability to confidence score (0-1)
                    confidence = min(1.0, max(0.0, 1.0 + segment.avg_logprob / 10))
                    
                    # Only include segments with sufficient confidence
                    if confidence > 0.65:  # Increased minimum confidence threshold
                        filtered_words.append(segment.text.strip())
                        avg_confidence += confidence
                        segment_count += 1
                        
                # Process word-level confidence if available
                if hasattr(segment, 'words') and segment.words:
                    for word in segment.words:
                        if hasattr(word, 'probability') and word.probability > 0.7:
                            # Only add words with high confidence
                            if word.word.strip() and len(word.word.strip()) > 1:  # Skip single characters
                                filtered_words.append(word.word.strip())
                                avg_confidence += word.probability
                                segment_count += 1
            
            # Join filtered words
            text = " ".join(filtered_words)
            
            # Calculate average confidence across all segments
            if segment_count > 0:
                self.transcription_confidence = avg_confidence / segment_count
            else:
                self.transcription_confidence = 0.0
                
            # Apply post-processing to improve text quality
            text = text.strip()
            # Fix common transcription errors
            text = re.sub(r'\s+', ' ', text)  # Remove multiple spaces
            
            # Filter out common filler words that appear when volume is low
            filler_words = ["um", "uh", "this is", "this is an", "this is an interview"]
            for filler in filler_words:
                text = re.sub(r'\b' + re.escape(filler) + r'\b', '', text, flags=re.IGNORECASE)
            
            # Clean up any resulting double spaces
            text = re.sub(r'\s+', ' ', text).strip()
            
            # If confidence is low but we still have text, provide feedback
            if self.transcription_confidence < 0.7 and text:
                print(f"\n⚠️ Speech recognition confidence is low ({self.transcription_confidence:.2f}). Try speaking more clearly and louder.")
            
            return text
        except Exception as e:
            print(f"Transcription error details: {e}")
            self.transcription_confidence = 0.0
            return ""
        except Exception as e:
            print(f"Transcription error details: {e}")
            self.transcription_confidence = 0.0
            return ""
    
    def stop_recording(self):
        """Stop recording and evaluate interview answer"""
        if not self.is_recording:
            print("⚠️  Not currently recording!")
            return
            
        # Reset the should_reset flag if it was set
        if hasattr(self, 'should_reset'):
            self.should_reset = False
            
        self.is_recording = False
        
        # Wait for threads to finish
        if self.record_thread:
            self.record_thread.join(timeout=1)
        if self.transcribe_thread:
            self.transcribe_thread.join(timeout=1)
        
        # Close stream
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
        
        print("\n" + "=" * 50)
        print("⏹️  Recording stopped!")
        
        # Provide feedback on speech recognition quality
        if hasattr(self, 'transcription_confidence'):
            if self.transcription_confidence < 0.5:
                print("\n🔴 Very low speech recognition quality detected!")
                print("Tips to improve:")
                print("  - Speak much louder and more clearly")
                print("  - Move closer to your microphone")
                print("  - Reduce background noise")
                print("  - Consider using text input ('t') instead")
                print("  - Press 'r' to reset and try again")
            elif self.transcription_confidence < 0.7:
                print("\n🟠 Speech recognition quality could be better.")
                print("Try speaking more clearly and a bit louder.")
        
        # Process accumulated text
        if self.current_session_text.strip():
            timestamp = time.strftime('%H:%M:%S')
            
            final_text = self.current_session_text.strip()
            q_num = self.current_question_index + 1
            print(f"\n📋 ANSWER TO Q{q_num} [{timestamp}]:")
            print(f"You said: '{final_text}'\n")
            
            # Display transcription confidence
            confidence_emoji = "✅" if self.transcription_confidence >= 0.8 else "⚠️" if self.transcription_confidence >= 0.6 else "❌"
            print(f"{confidence_emoji} Speech recognition confidence: {self.transcription_confidence:.2f}/1.00")
            
            # Provide feedback based on confidence
            if self.transcription_confidence < 0.6:
                print("\n💡 Your speech was difficult to recognize. Try these tips:")
                print("  - Speak more slowly and clearly")
                print("  - Enunciate technical terms carefully")
                print("  - Consider using text input ('t') for better accuracy")
                print("  - Press 'r' to reset and try again")
            
            # Store answer
            self.answers[self.current_question_index] = final_text
            
            # Store session for transcript
            self.all_sessions.append({
                'question_num': q_num,
                'question': self.generated_questions[self.current_question_index],
                'timestamp': timestamp,
                'answer': final_text
            })
            
            # Evaluate the answer
            self.evaluate_answer(self.current_question_index)
        else:
            print("⚠️  No speech detected in this session")
        
        print("=" * 50)
        if self.current_question_index < len(self.generated_questions) - 1:
            print("💡 Ready for next question! Press 'a' to continue to the next question")
        else:
            print("💡 All questions completed! Press 'r' to see your results")
            
    def evaluate_answer(self, question_index):
        """Evaluate interview answer and provide feedback"""
        try:
            question = self.generated_questions[question_index]
            answer = self.answers[question_index]
            
            print("🤖 Evaluating your answer...")
            
            prompt = f"""Evaluate this interview answer for the following job description and question:

JOB DESCRIPTION:
{self.job_description}

QUESTION:
{question}

CANDIDATE'S ANSWER:
{answer}

Provide a detailed evaluation with:
1. Overall rating (1-10)
2. Strengths of the answer (at least 3 specific points)
3. Areas for improvement (at least 3 specific points with actionable advice)
4. A better version of the answer that maintains the candidate's style but addresses weaknesses
5. Key skills demonstrated in the answer (rate each skill on a scale of 1-10)
6. Communication effectiveness (clarity, conciseness, structure)
7. Technical accuracy (correctness of information, depth of knowledge)
8. Specific examples of what worked well and what didn't

Format your response with clear section headers and bullet points for each strength and area for improvement."""
            
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt,
                options={
                    "temperature": 0.3,
                    "num_predict": 2000
                }
            )
            
            evaluation = response['response'].strip()
            self.evaluations[question_index] = evaluation
            
            # Extract skills and ratings for final assessment
            self._extract_skills_from_evaluation(evaluation)
            
            print(f"\n📊 EVALUATION:")
            print("=" * 60)
            print(evaluation)
            print("=" * 60)
            
            # Prompt user to continue to next question
            if question_index < len(self.generated_questions) - 1:
                print("\n💡 Ready for next question! Press 'a' to continue to the next question or 't' to type your answer.")
            else:
                print("\n🎉 All questions completed! Press 'r' to see your comprehensive results.")
            
        except Exception as e:
            print(f"❌ Evaluation error: {e}")
            
    def _extract_skills_from_evaluation(self, evaluation):
        """Extract skills and ratings from evaluation for final assessment"""
        try:
            # Look for skills mentioned in the evaluation
            skills_pattern = r"(?:skills demonstrated|key skills|demonstrated skills|showed skills|exhibited skills)[:\s]+(.*?)(?=\n\n|\n[A-Z]|$)"
            skills_match = re.search(skills_pattern, evaluation, re.IGNORECASE | re.DOTALL)
            
            if skills_match:
                skills_text = skills_match.group(1).strip()
                # Split by common separators
                skills = re.split(r'[,;]\s*', skills_text)
                
                # Update skills dictionary
                for skill in skills:
                    skill = skill.strip().lower()
                    if skill and len(skill) > 2:  # Avoid empty or very short skills
                        if skill in self.skills_rating:
                            self.skills_rating[skill] += 1
                        else:
                            self.skills_rating[skill] = 1
            
            # Look for rating
            rating_pattern = r"(?:rating|score|grade)[:\s]*(\d+)[\s/]*10"
            rating_match = re.search(rating_pattern, evaluation, re.IGNORECASE)
            
            if rating_match:
                rating = int(rating_match.group(1))
                # Store rating with the skill "overall_performance"
                if "overall_performance" in self.skills_rating:
                    self.skills_rating["overall_performance"] += rating
                else:
                    self.skills_rating["overall_performance"] = rating
                    
        except Exception as e:
            print(f"⚠️ Error extracting skills: {e}")
    
    def get_text_answer(self):
        """Get text input for current question instead of voice"""
        # Check if we have questions generated
        if not self.generated_questions:
            print("❌ Please generate interview questions first")
            return
            
        # Stop recording if it's active
        if self.is_recording:
            print("🔄 Switching from voice to text input...")
            self.stop_recording()
            
        # Move to next question if we've completed the current one
        if self.current_question_index < len(self.generated_questions) - 1 and \
           (self.current_question_index == -1 or self.answers[self.current_question_index]):
            self.current_question_index += 1
            
        # Display current question
        q_num = self.current_question_index + 1
        print(f"\n🎯 CURRENT QUESTION (Q{q_num}/{len(self.generated_questions)}):") 
        print(f"{self.generated_questions[self.current_question_index]}")
        
        print("\n📝 TYPE YOUR ANSWER (press Enter twice when finished):")
        print("=" * 50)
        
        # Collect lines until empty line is entered
        lines = []
        while True:
            line = input()
            if not line.strip():
                break
            lines.append(line)
        
        if not lines:
            print("⚠️ No answer entered")
            return
            
        # Join lines and process as an answer
        answer_text = "\n".join(lines)
        timestamp = time.strftime('%H:%M:%S')
        
        print(f"\n📋 ANSWER TO Q{q_num} [{timestamp}]:")
        print(f"You wrote: '{answer_text}'\n")
        
        # Store answer
        self.answers[self.current_question_index] = answer_text
        
        # Store session for transcript
        self.all_sessions.append({
            'question_num': q_num,
            'question': self.generated_questions[self.current_question_index],
            'timestamp': timestamp,
            'answer': answer_text
        })
        
        # Evaluate the answer
        self.evaluate_answer(self.current_question_index)
    
    def show_interview_results(self):
        """Show comprehensive interview results and feedback"""
        if not self.all_sessions:
            print("📝 No interview answers recorded yet")
            return
            
        # Check if all questions have been answered
        unanswered = sum(1 for a in self.answers if not a)
        if unanswered > 0:
            print(f"⚠️ You still have {unanswered} unanswered questions")
            self._display_questions()
            return
            
        print(f"\n📊 INTERVIEW RESULTS SUMMARY:")
        print("=" * 60)
        
        # Generate comprehensive interview feedback with evaluations for each question
        qa_eval_pairs = ""
        for i, (q, a) in enumerate(zip(self.generated_questions, self.answers)):
            eval_text = self.evaluations[i] if i < len(self.evaluations) and self.evaluations[i] else "No evaluation available"
            qa_eval_pairs += f"Q{i+1}: {q}\nA: {a}\n\nEVALUATION:\n{eval_text}\n\n"
        
        prompt = f"""Provide a comprehensive interview performance assessment based on these questions, answers and evaluations for the following job:

JOB DESCRIPTION:
{self.job_description}

QUESTIONS, ANSWERS AND EVALUATIONS:
{qa_eval_pairs}

Provide a detailed assessment with:
1. Overall interview score (1-100)
2. Communication skills rating (1-10) with specific examples
3. Technical knowledge rating (1-10) with specific examples
4. Cultural fit assessment (1-10) with specific examples
5. Top 3 strengths demonstrated in the interview
6. Top 3 areas for improvement
7. Question-by-question summary highlighting the strongest and weakest responses
8. Final recommendation (Hire, Consider, or Do Not Hire)

Format your response with clear section headers and bullet points for strengths and areas for improvement."""
        
        try:
            print("🤖 Generating comprehensive interview assessment...")
            
            response = ollama.generate(
                model=self.ollama_model,
                prompt=prompt,
                options={
                    "temperature": 0.3,
                    "num_predict": 3000
                }
            )
            
            assessment = response['response'].strip()
            print(f"\n{assessment}\n")
            print("=" * 60)
            
            # Save the assessment
            self.save_interview_results(assessment)
                
        except Exception as e:
            print(f"❌ Assessment error: {e}")
    
    def show_all_answers(self):
        """Show summary of all interview questions and answers"""
        if not self.all_sessions:
            print("📝 No answers recorded yet")
            return
            
        print(f"\n📊 YOUR INTERVIEW ANSWERS ({len(self.all_sessions)} total):")
        print("=" * 60)
        
        for session in self.all_sessions:
            print(f"Q{session['question_num']}: {session['question']}")
            print(f"A: {session['answer']}\n")
            if 'question_num' - 1 < len(self.evaluations) and self.evaluations[session['question_num']-1]:
                # Extract just the rating from evaluation
                rating_pattern = r"(?:rating|score|grade)[:\s]*(\d+)[\s/]*10"
                rating_match = re.search(rating_pattern, self.evaluations[session['question_num']-1], re.IGNORECASE)
                rating = rating_match.group(1) if rating_match else "?"
                print(f"Rating: {rating}/10\n")
        
        print("=" * 60)
    
    def save_interview_results(self, assessment=""):
        """Save all interview questions, answers and assessment to file"""
        if not self.all_sessions:
            print("📝 No interview answers to save")
            return
            
        filename = f"interview_results_{int(time.time())}.txt"
        with open(filename, "w") as f:
            f.write(f"Interview Preparation Results - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("JOB DESCRIPTION:\n")
            f.write(f"{self.job_description}\n\n")
            
            f.write("QUESTIONS AND ANSWERS:\n")
            for i, (question, answer) in enumerate(zip(self.generated_questions, self.answers)):
                if answer:  # Only include answered questions
                    f.write(f"Q{i+1}: {question}\n")
                    f.write(f"A: {answer}\n\n")
                    if i < len(self.evaluations) and self.evaluations[i]:
                        f.write(f"Evaluation:\n{self.evaluations[i]}\n\n")
            
            if assessment:
                f.write("\nOVERALL ASSESSMENT:\n")
                f.write(f"{assessment}\n")
        
        print(f"💾 Interview results saved to {filename}")
    
    def save_transcript(self):
        """Save all interview questions to file"""
        # Just an alias for save_interview_results
        self.save_interview_results()
    
    def run(self):
        """Main control loop"""
        print(f"🎯 {self.app_name}")
        print("=" * 50)
        print("Setup:")
        print("  'j' + Enter = Set job description")
        print("  'u' + Enter = Upload resume")
        print("  'g' + Enter = Generate interview questions")
        print("=" * 50)
        print("Interview:")
        print("  'a' + Enter = Start voice recording for answer")
        print("  's' + Enter = Stop recording & evaluate answer")
        print("  't' + Enter = Type your answer instead of speaking")
        print("  'n' + Enter = Move to next question (after evaluation)")
        print("  'v' + Enter = View all questions and answers")
        print("  'r' + Enter = Show interview results and assessment")
        print("  'd' + Enter = Save interview transcript")
        print("  'q' + Enter = Exit")
        print("=" * 50)
        print("💡 Ready! First set job description with 'j', then upload resume with 'u'")
        
        while self.is_running:
            try:
                if not self.is_recording:
                    command = input("\n> ").strip().lower()
                else:
                    # While recording, check for 's' command
                    command = input().strip().lower()
                
                if command == 'j':
                    self.set_job_description()
                elif command == 'u':
                    self.upload_resume()
                elif command == 'g':
                    self.generate_interview_questions()
                elif command == 'a':
                    # Check if current question has been answered and evaluated
                    if (self.current_question_index >= 0 and 
                        self.current_question_index < len(self.answers) and 
                        self.answers[self.current_question_index] and 
                        not self.evaluations[self.current_question_index]):
                        print("⚠️ Please wait for the current answer to be evaluated before moving to the next question.")
                    else:
                        self.start_recording()
                elif command == 's':
                    self.stop_recording()
                elif command == 'r' and self.is_recording:
                    # Reset during recording
                    self.should_reset = True
                elif command == 't':
                    # Check if current question has been answered and evaluated
                    if (self.current_question_index >= 0 and 
                        self.current_question_index < len(self.answers) and 
                        self.answers[self.current_question_index] and 
                        not self.evaluations[self.current_question_index]):
                        print("⚠️ Please wait for the current answer to be evaluated before moving to the next question.")
                    else:
                        self.get_text_answer()
                elif command == 'n':
                    # Move to next question only if current one is evaluated
                    if (self.current_question_index >= 0 and 
                        self.current_question_index < len(self.answers) and 
                        self.answers[self.current_question_index] and 
                        self.evaluations[self.current_question_index]):
                        if self.current_question_index < len(self.generated_questions) - 1:
                            self.current_question_index += 1
                            print(f"\n🎯 MOVED TO QUESTION {self.current_question_index + 1}:")
                            print(f"{self.generated_questions[self.current_question_index]}")
                            print("\nUse 'a' to start answering with voice or 't' to type your answer.")
                        else:
                            print("🎉 All questions completed! Press 'r' to see your comprehensive results.")
                    else:
                        print("⚠️ Please answer and wait for the current question to be evaluated first.")
                elif command == 'v':
                    self.show_all_answers()
                elif command == 'r' and not self.is_recording:
                    # If we have an answer for the current question but no evaluation yet,
                    # this means we just stopped recording and want to reset
                    if (self.current_question_index >= 0 and 
                        self.current_question_index < len(self.answers) and 
                        self.answers[self.current_question_index] and 
                        not self.evaluations[self.current_question_index]):
                        print("🔄 Resetting your answer. You can try again.")
                        # Remove the last answer
                        self.answers[self.current_question_index] = ""
                        # Remove the last session if it exists
                        if self.all_sessions and self.all_sessions[-1]['question_num'] == self.current_question_index + 1:
                            self.all_sessions.pop()
                        print(f"\n🎯 CURRENT QUESTION (Q{self.current_question_index+1}/{len(self.generated_questions)}):\n{self.generated_questions[self.current_question_index]}")
                        print("\nUse 'a' to start answering with voice or 't' to type your answer.")
                    else:
                        # Otherwise show interview results
                        self.show_interview_results()
                elif command == 'd':
                    self.save_transcript()
                elif command == 'q':
                    print("👋 Thank you for using the Interview Preparation Assistant!")
                    self.cleanup()
                    break
                else:
                    if not self.is_recording:
                        print("❓ Unknown command. Use: j, u, g, a, s, t, n, v, r, d, or q")
                    
            except KeyboardInterrupt:
                print("\n👋 Exiting...")
                self.cleanup()
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def cleanup(self):
        """Clean up resources"""
        if self.is_recording:
            self.stop_recording()
        
        self.is_running = False
        
        if hasattr(self, 'audio') and self.audio:
            self.audio.terminate()
        
        # Auto-save if sessions exist
        if self.all_sessions:
            self.save_transcript()

def main():
    print("🚀 Starting Interview Preparation Assistant")
    print("Practice interview questions with AI-powered evaluation and feedback")
    
    assistant = InterviewPrepAssistant(
        whisper_model="base",
        ollama_model="llama3.2:latest",
        ollama_url="http://localhost:11434"
    )
    
    assistant.run()

if __name__ == "__main__":
    main()