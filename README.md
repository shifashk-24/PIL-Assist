# PIL Assist (Local AI + Python Auth)

## What works now
- PIL chat backend uses local Ollama through Python/Flask
- Modes: PIL Q&A, acceptability check, PIL draft generation
- Upload PDFs/images and ask questions
- Login/Signup with Python backend
- Google login through backend OAuth routes
- Chat page is auth-protected

## 1) Install Python dependencies
```bash
py -m pip install -r requirements.txt
```

## 2) Configure environment
Copy `.env.example` to `.env` and update values as needed:
```env
PORT=3002
AI_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.1:8b
OLLAMA_VISION_MODEL=llava:7b
MAX_FILE_MB=100
GOOGLE_CLIENT_ID=your_google_client_id
GOOGLE_CLIENT_SECRET=your_google_client_secret
GOOGLE_REDIRECT_URI=http://localhost:3002/auth/google/callback
SECRET_KEY=your_random_secret_key
```

## 3) Install and run Ollama
1. Install Ollama: https://ollama.com/download
2. Pull models:
```bash
ollama pull llama3.1:8b
ollama pull llava:7b
```
3. Start Ollama:
```bash
ollama serve
```

## 4) Configure Google OAuth
1. Create OAuth credentials in Google Cloud Console
2. Add authorized origin:
   - `http://localhost:3002`
3. Add authorized redirect URI:
   - `http://localhost:3002/auth/google/callback`
4. Put the client ID and client secret in `.env`

## 5) Run app
```bash
py app.py
```
Open:
- `http://localhost:3002/index.html`
- `http://localhost:3002/login.html`
- `http://localhost:3002/pilgpt.html`

## Security
- Never commit real Google client secrets in public repos.
- If any secret was exposed, rotate it and update `.env`.
