from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai
from fastapi.middleware.cors import CORSMiddleware
import os

class ChatRequest(BaseModel):
    message: str

# Load environment variables
load_dotenv()

app = FastAPI()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True
)

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def get_gemini_response(user_msg):
    try:
        # Initialize Gemini model
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        # System prompt for AQI chatbot
        system_prompt = """You are AQI Assistant - a helpful AI assistant for Air Quality Index monitoring and environmental awareness. 
        
        Your expertise includes:
        - Air Quality Index (AQI) information and interpretation
        - Pollution sources and their health impacts
        - Environmental policies and regulations in India/Delhi NCR
        - Health recommendations based on AQI levels
        - Pollution complaint procedures
        - Nearby healthcare facilities and AQI shelters
        - Real-time AQI data and forecasts
        
        Please provide accurate, helpful information about air quality and environmental concerns.
        Focus on Delhi NCR region but provide general information when needed.
        If users ask questions outside these topics, politely guide them back to AQI-related discussions.
        Write concise, practical answers focused on the user's query."""
        
        full_prompt = f"{system_prompt}\n\nUser Question: {user_msg}"
        
        response = model.generate_content(full_prompt)
        return response.text
        
    except Exception as e:
        return f"I apologize, but I'm experiencing technical difficulties. Error: {str(e)}"

@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        if not request.message.strip():
            return {
                "success": False,
                "response": None,
                "error": "Message cannot be empty"
            }
            
        reply = get_gemini_response(request.message)
        return {
            "success": True,
            "response": reply,
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "response": None,
            "error": str(e)
        }

@app.get("/")
async def root():
    return {"message": "AQI Chatbot API with Gemini is running!"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Additional endpoint for testing Gemini connection
@app.get("/test-gemini")
async def test_gemini():
    try:
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content("Say 'Gemini is working' in a creative way.")
        return {
            "success": True,
            "message": "Gemini API is connected successfully",
            "response": response.text
        }
    except Exception as e:
        return {
            "success": False,
            "message": "Gemini API connection failed",
            "error": str(e)
        }
