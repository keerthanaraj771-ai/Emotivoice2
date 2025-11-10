
import json
from fastapi import FastAPI,File,UploadFile,HTTPException,Depends,Form,status
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
import librosa
from motor.motor_asyncio import AsyncIOMotorClient
from pydantic import BaseModel
import torch
from auth_utils import client,db,get_current_active_user,create_access_token, verify_password, hash_password, ACCESS_TOKEN_EXPIRE_MINUTES, users_collection
from uuid import uuid4
from datetime import datetime,timedelta
from mutagen.mp3 import MP3
from bson import ObjectId
import shutil
import os
import wave
import contextlib
import sys
from typing import Dict,Any,Optional
from transformers.models.wav2vec2 import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification
import tempfile
import io
import subprocess
from pydub import AudioSegment
from transformers.models.auto.processing_auto import AutoProcessor

app=FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
audio_collection = db["audio_records"]
emotion_collection=db["emotion_results"]
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
# Load your saved fine-tuned model
#make sure u hv this folder
model_name = "./emotion_recognition_model"  # Path to your saved model directory
# processor = Wav2Vec2Processor.from_pretrained(model_name)
@app.on_event("startup")
async def load_model():
    global model,processor
    try:
        # Try loading the processor directly
        processor = Wav2Vec2Processor.from_pretrained(model_name)
    except Exception as e:
        print(f"Error loading processor directly: {e}")
        # If that fails, try loading with AutoProcessor
        try:
            processor = AutoProcessor.from_pretrained(model_name)
        except Exception as e2:
            print(f"Error with AutoProcessor: {e2}")
            # If that also fails, unpack the tuple if that's what's returned
            processor_tuple = Wav2Vec2Processor.from_pretrained(model_name)
            processor = processor_tuple[0] if isinstance(processor_tuple, tuple) else processor_tuple
    model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
    print("Model loaded successfully!")
    model.eval()

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
# inputs = prepare_audio_features(audio_file) # Replace with your preprocessing

# # Move inputs to device and run model
# inputs = inputs.to(device)
# outputs = model(inputs)
# Map indices to emotion labels
emotion_mapping = {
    0: "angry",
    1: "disgust",
    2: "fear", 
    3: "happy",
    4: "neutral",
    5: "suprise",
    6: "sad"
}
class UserLogin(BaseModel):
    username: str
    password: str

class UserCreate(BaseModel):
    username: str
    password: str
    email: str
    
class TokenResponse(BaseModel):
    access_token: str
    token_type: str

UPLOAD_DIR = Path('uploads')
# UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
os.makedirs(UPLOAD_DIR,exist_ok=True)
@app.get("/")
async def root():
    return {"message": "Speech Emotion Recognition API is running. POST an audio file to /predict"}

@app.post("/predict/{file_id}")
async def predict_emotion(file_id: str):
    # Read uploaded audio file
    audio_record=await audio_collection.find_one({"_id":ObjectId(file_id)})
    if not audio_record:
        return {"error": "File not found"}
    
    # Get the file path
    file_path = audio_record["file_path"]
    # Load audio using librosa
    speech, sr = librosa.load(file_path, sr=16000)
    
    # Preprocess audio for the model
    inputs = processor(
        speech, 
        sampling_rate=16000, 
        return_tensors="pt", 
        padding=True
    ) 
    
    # Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get the predicted class
    predicted_class = torch.argmax(outputs.logits, dim=1).item()
    emotion = emotion_mapping[int(predicted_class)]
    
    # Include confidence scores for all emotions
    confidence_scores = torch.nn.functional.softmax(outputs.logits[0], dim=0)
    all_scores = {emotion_mapping[i]: float(confidence_scores[i]) for i in range(len(emotion_mapping))}
    emotion_result = {
        "audio_id": ObjectId(file_id),
        "emotion": emotion,
        "processed_at": datetime.now(),
        "confidence_scores":all_scores
    }
    result = await emotion_collection.insert_one(emotion_result)
    return {
        "resultId":str(result.inserted_id),
        "predicted_emotion": emotion,
        "confidence_scores": all_scores,
        "audioFilename": audio_record["filename"]
    }

@app.post("/upload")
async def create_upload_file(file: UploadFile = File(...)):
    data = await file.read()
    original_filename = file.filename if file.filename is not None else "default_filename.txt"
    
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{original_filename}"
    save_to = UPLOAD_DIR / filename
    with open(save_to, 'wb') as f:
        f.write(data)
    duration = None

    converted_file_path = save_to
        # Convert webm to wav if needed
    if original_filename.lower().endswith(".webm"):
        try:
            # Create wav filename with same base name
            base_name = original_filename
            if "." in base_name:
                base_name = base_name[:base_name.rfind('.')]
            
            wav_filename = f"{timestamp}_{base_name}.wav"
            wav_path = UPLOAD_DIR / wav_filename
            
            # Use ffmpeg to convert webm to wav
            subprocess.run([
                'ffmpeg', '-i', str(save_to),
                '-acodec', 'pcm_s16le',
                '-ar', '44100',
                str(wav_path)
            ], check=True)
            
            # Update filename and path to the converted file
            filename = wav_filename
            converted_file_path = wav_path
            print(f"Converted WEBM to WAV: {wav_filename}")
        except Exception as e:
            print(f"Error converting WEBM to WAV: {e}")
    
    # Calculate audio duration
    try:
        audio = AudioSegment.from_file(str(converted_file_path))
        duration = round(len(audio) / 1000, 2)  # Convert milliseconds to seconds
    except Exception as e:
        print(f"Error calculating duration with pydub: {e}")
        # Fallback to original methods
        try:
            if str(converted_file_path).lower().endswith(".wav"):
                with contextlib.closing(wave.open(str(converted_file_path), 'r')) as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    duration = round(frames / float(rate), 2)
            elif str(converted_file_path).lower().endswith(".mp3"):
                audio = MP3(converted_file_path)
                duration = round(audio.info.length, 2)
        except Exception as e:
            print(f"Error calculating duration with fallback method: {e}")
   
    audio_doc = {
        "filename": filename,
        "original_filename":original_filename,
        "file_path": str(converted_file_path),
        "duration": duration,
        "uploaded_at": datetime.utcnow(),
        
    }

    result= await audio_collection.insert_one(audio_doc)

    return {
        "message": "Upload successful",
        "fileId": str(result.inserted_id),
        "duration": duration,
        "file_path": str(converted_file_path)
    }

@app.get("/results/{file_id}")
async def get_results(file_id: str):
        # Find the emotion result for this audio
    emotion_result = await emotion_collection.find_one({"audio_id": ObjectId(file_id)})
    if not emotion_result:
        return {"error": "Results not found"}
        
        # Get audio details
    audio_record = await audio_collection.find_one({"_id": ObjectId(file_id)})
        
    return {
        "resultId": str(emotion_result["_id"]),
        "audioId": file_id,
        "filename": audio_record["original_filename"],
        "confidence_scores":emotion_result["confidence_scores"],
        "emotion": emotion_result["emotion"],
        "processed_at": emotion_result["processed_at"]
    }



@app.post("/register")
async def register(user: UserCreate):
    existing_user = await users_collection.find_one({"username": user.username})
    if existing_user:
        raise HTTPException(status_code=400, detail="Username already taken")
    
    hashed_pwd = hash_password(user.password)
    user_dict = {"username": user.username, "password": hashed_pwd,"email":user.email,"disabled":False}
    await users_collection.insert_one(user_dict)
    return {"message": "User registered successfully"}

@app.post("/token")
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = await users_collection.find_one({"username": form_data.username})
    if not user or not verify_password(form_data.password,user["password"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials",headers={"WWW-Authenticate": "Bearer"})
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": str(user["_id"])}, 
        expires_delta=access_token_expires
    )
    
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/me")
async def get_me(current_user = Depends(get_current_active_user)):
    return {"user": current_user}
class JSONEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, ObjectId):
            return str(o)
        return json.JSONEncoder.default(self, o)

# Endpoint to get latest 5 reports with joined data
@app.get("/api/previous-reports")
async def get_previous_reports():
    try:
        # Aggregation pipeline to join audio_record and emotion_results collections
        pipeline = [
            {
                "$lookup": {
                    "from": "emotion_results",
                    "localField": "_id",
                    "foreignField": "audio_id",
                    "as": "emotion_data"
                }
            },
            {
                "$match": {
                    "emotion_data": {"$ne": []}  # Only include records that have emotion results
                }
            },
            {
                "$unwind": "$emotion_data"  # Flatten the emotion_data array
            },
            {
                "$sort": {
                    "emotion_data.processed_at": -1  # Sort by processing time (latest first)
                }
            },
            {
                "$limit": 5  # Get latest 5 records
            },
            {
                "$project": {
                    "_id": 1,
                    "record_id": 1,
                    "file_path": 1,
                    "duration": 1,
                    "uploaded_at": 1,
                    "emotion": "$emotion_data.emotion",
                    "processed_at": "$emotion_data.processed_at"
                }
            }
        ]
        
        # Execute aggregation asynchronously
        reports_cursor = audio_collection.aggregate(pipeline)
        reports = await reports_cursor.to_list(length=None)
        
        # Format data for frontend
        formatted_reports = []
        for report in reports:
            # Extract filename from file_path
            filename = os.path.basename(report.get("file_path", "Unknown"))
            
            # Format dates
            processed_date = report.get("processed_at", report.get("uploaded_at"))
            if processed_date:
                date_str = processed_date.strftime("%Y-%m-%d")
                time_str = processed_date.strftime("%H:%M:%S")
            else:
                date_str = "Unknown"
                time_str = "Unknown"
            
            formatted_report = {
                "id": str(report["_id"]),
                "record_id": report.get("record_id", "Unknown"),
                "filename": filename,
                "emotion": report.get("emotion", "Unknown").upper(),
                "confidence": round(report.get("duration", 0) / 10, 2),  # Mock confidence based on duration
                "date": date_str,
                "time": time_str,
                "duration": report.get("duration", 0)
            }
            formatted_reports.append(formatted_report)
        
        return {"reports": formatted_reports}
    
    except Exception as e:
        print(f"Error in get_previous_reports: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    