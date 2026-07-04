import openai
import csv
import sys
import os
import re
import time

API_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_NAME = "llama-3.1-8b-instant"
API_KEY = "YOUR_GROQ_API_KEY"
TIMEOUT = 300  # seconds - local LLMs can be slow
