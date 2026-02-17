import os
from typing import List, Dict, Any
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from langserve import add_routes
from langchain.callbacks.base import BaseCallbackHandler
from langchain.schema import LLMResult
from pydantic import BaseModel

# Import our chain
from chain import create_rag_chain

# Create FastAPI app
app = FastAPI(
    title="🌾 Agricultural RAG API",
    version="1.0.0",
    description="Ask questions about agriculture, crops, pests, and farming practices"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom callback handler for streaming
class StreamingCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        self.tokens = []
    
    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.tokens.append(token)
    
    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        print(f"Generated {len(self.tokens)} tokens")

# Create the RAG chain
print("Initializing Agricultural RAG system...")
rag_chain = create_rag_chain()
print("System ready!")

# Define request/response models
class Query(BaseModel):
    question: str

class Response(BaseModel):
    answer: str
    sources: List[str]

# Add custom endpoint
@app.post("/ask", response_model=Response)
async def ask_question(query: Query):
    """Ask a question to the agricultural assistant"""
    result = rag_chain.invoke({"query": query.question})
    
    # Extract sources
    sources = []
    for doc in result.get('source_documents', [])[:3]:
        sources.append(doc.page_content[:150] + "...")
    
    return Response(
        answer=result['result'],
        sources=sources
    )

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": "flan-t5-small"}

# Add LangServe routes
add_routes(
    app,
    rag_chain,
    path="/rag",
    enabled_endpoints=["invoke", "batch", "stream"],
    playground_type="default"
)

# Root endpoint with HTML UI
@app.get("/")
async def root():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🌾 Agricultural RAG Assistant</title>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                min-height: 100vh;
            }
            .container {
                background: white;
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 10px 40px rgba(0,0,0,0.1);
            }
            h1 {
                color: #2c3e50;
                text-align: center;
                margin-bottom: 10px;
            }
            .subtitle {
                text-align: center;
                color: #7f8c8d;
                margin-bottom: 30px;
            }
            .endpoints {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 20px;
                margin: 30px 0;
            }
            .card {
                background: #f8f9fa;
                border-radius: 10px;
                padding: 20px;
                border-left: 4px solid #27ae60;
            }
            .card h3 {
                margin: 0 0 10px 0;
                color: #27ae60;
            }
            .card p {
                margin: 5px 0;
                color: #34495e;
            }
            .card code {
                background: #ecf0f1;
                padding: 5px 10px;
                border-radius: 5px;
                display: inline-block;
                margin-top: 10px;
            }
            .test-area {
                background: #f8f9fa;
                border-radius: 10px;
                padding: 20px;
                margin: 30px 0;
            }
            textarea {
                width: 100%;
                padding: 15px;
                border: 2px solid #e0e0e0;
                border-radius: 10px;
                font-size: 16px;
                margin: 10px 0;
                box-sizing: border-box;
            }
            button {
                background: #27ae60;
                color: white;
                border: none;
                padding: 15px 30px;
                border-radius: 10px;
                font-size: 16px;
                cursor: pointer;
                transition: background 0.3s;
            }
            button:hover {
                background: #219a52;
            }
            .response {
                background: #2c3e50;
                color: white;
                padding: 20px;
                border-radius: 10px;
                margin-top: 20px;
                white-space: pre-wrap;
            }
            .example-questions {
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
                margin: 20px 0;
            }
            .example-tag {
                background: #e0e0e0;
                padding: 8px 15px;
                border-radius: 20px;
                cursor: pointer;
                transition: background 0.3s;
            }
            .example-tag:hover {
                background: #27ae60;
                color: white;
            }
            .footer {
                text-align: center;
                margin-top: 30px;
                color: #7f8c8d;
            }
            a {
                color: #27ae60;
                text-decoration: none;
            }
            a:hover {
                text-decoration: underline;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🌾 Agricultural RAG Assistant</h1>
            <p class="subtitle">Ask anything about farming, crops, pests, and sustainable agriculture</p>
            
            <div class="endpoints">
                <div class="card">
                    <h3>📚 API Endpoints</h3>
                    <p><strong>POST /ask</strong> - Ask a question</p>
                    <p><strong>GET /health</strong> - Health check</p>
                    <p><strong>POST /rag/invoke</strong> - LangServe invoke</p>
                    <p><strong>POST /rag/stream</strong> - Streaming responses</p>
                    <code>curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "How to grow tomatoes?"}'</code>
                </div>
                
                <div class="card">
                    <h3>🔧 Playgrounds</h3>
                    <p><a href="/rag/playground/" target="_blank">LangServe Playground</a> - Test the RAG chain</p>
                    <p><a href="/docs" target="_blank">FastAPI Docs</a> - Interactive API documentation</p>
                    <p><a href="/redoc" target="_blank">ReDoc</a> - Alternative API docs</p>
                </div>
            </div>
            
            <div class="test-area">
                <h3>🔍 Test the Assistant</h3>
                <div class="example-questions">
                    <span class="example-tag" onclick="setQuestion('How do I control aphids organically?')">🐛 Aphids control</span>
                    <span class="example-tag" onclick="setQuestion('What conditions do tomatoes need?')">🍅 Growing tomatoes</span>
                    <span class="example-tag" onclick="setQuestion('Tell me about powdery mildew')">🌿 Powdery mildew</span>
                    <span class="example-tag" onclick="setQuestion('What is crop rotation?')">🔄 Crop rotation</span>
                    <span class="example-tag" onclick="setQuestion('How does drip irrigation work?')">💧 Drip irrigation</span>
                </div>
                
                <textarea id="question" rows="3" placeholder="Type your agricultural question here...">How do I control aphids organically?</textarea>
                <button onclick="askQuestion()">Ask Question 🌾</button>
                
                <div id="response" class="response" style="display: none;"></div>
            </div>
            
            <div class="footer">
                <p>Powered by LangServe • FLAN-T5 • FAISS • 🌾 Agricultural Knowledge Base</p>
                <p>Built with ❤️ for farmers and agricultural enthusiasts</p>
            </div>
        </div>
        
        <script>
            function setQuestion(q) {
                document.getElementById('question').value = q;
            }
            
            async function askQuestion() {
                const question = document.getElementById('question').value;
                const responseDiv = document.getElementById('response');
                
                responseDiv.style.display = 'block';
                responseDiv.innerHTML = '🤔 Thinking...';
                
                try {
                    const res = await fetch('/ask', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json'
                        },
                        body: JSON.stringify({ question: question })
                    });
                    
                    const data = await res.json();
                    
                    let html = '<strong>🤖 Answer:</strong><br>' + data.answer + '<br><br>';
                    
                    if (data.sources && data.sources.length > 0) {
                        html += '<strong>📚 Sources:</strong><br>';
                        data.sources.forEach((source, i) => {
                            html += (i+1) + '. ' + source + '<br>';
                        });
                    }
                    
                    responseDiv.innerHTML = html;
                } catch (error) {
                    responseDiv.innerHTML = '❌ Error: ' + error.message;
                }
            }
            
            // Auto-submit on page load
            window.onload = function() {
                setTimeout(askQuestion, 500);
            };
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 50)
    print("🚀 Starting Agricultural RAG Server")
    print("=" * 50)
    print("\n📡 Server will be available at:")
    print("   🌐 http://localhost:8000")
    print("   📚 http://localhost:8000/docs")
    print("   🎮 http://localhost:8000/rag/playground/")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 50)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)