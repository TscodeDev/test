"""
Semantic Search Pipeline for Candidate Profiles
Includes data ingestion, preprocessing, chunking, and vector search with versioning
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import chromadb
from chromadb.config import Settings
import hashlib
import time
import re
from datetime import datetime
import json

# Initialize FastAPI
app = FastAPI(title="Semantic Search Pipeline")

# Initialize ChromaDB (in-memory)
chroma_client = chromadb.Client(Settings(
    anonymized_telemetry=False,
    is_persistent=False
))

# Create or get collection
try:
    collection = chroma_client.create_collection(
        name="candidate_profiles",
        metadata={"hnsw:space": "cosine"}
    )
except:
    collection = chroma_client.get_collection("candidate_profiles")

# ==================== MODELS ====================

class Profile(BaseModel):
    id: str
    name: str
    experience: str
    skills: List[str]
    bio: str

class IngestRequest(BaseModel):
    profiles: List[Profile]
    embeddingVersion: Optional[str] = "v1"
    extractionVersion: Optional[str] = "v1"

class IngestResponse(BaseModel):
    profilesIngested: int
    chunksCreated: int
    timeTaken: float
    message: str

class SearchResult(BaseModel):
    chunkText: str
    similarityScore: float
    candidateId: str
    candidateName: str
    embeddingVersion: str
    extractionVersion: str
    chunkIndex: int

class SearchResponse(BaseModel):
    results: List[SearchResult]
    queryTime: float


# ==================== PREPROCESSING ====================

def normalize_text(text: str) -> str:
    """Normalize text by removing extra whitespace and lowercasing"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep punctuation for sentence boundaries
    text = re.sub(r'[^\w\s.,!?-]', '', text)
    return text.strip()

def extract_fields_with_ai(profile: Profile, extraction_version: str) -> dict:
    """
    Mock AI extraction of structured fields from bio
    In production, this would call an LLM API
    """
    bio_lower = profile.bio.lower()
    
    # Simple keyword extraction (mock AI)
    extracted = {
        "years_of_experience": len(re.findall(r'\d+\s*years?', bio_lower)),
        "education_level": "bachelor" if "bachelor" in bio_lower else "master" if "master" in bio_lower else "unknown",
        "specializations": [],
        "extraction_version": extraction_version,
        "extracted_at": datetime.now().isoformat()
    }
    
    # Extract potential specializations
    specialization_keywords = ["machine learning", "data science", "backend", "frontend", 
                               "devops", "cloud", "mobile", "ai", "nlp"]
    for keyword in specialization_keywords:
        if keyword in bio_lower:
            extracted["specializations"].append(keyword)
    
    return extracted

def semantic_chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """
    Chunk text into semantic windows using sentence-aware splitting
    Strategy: Split by sentences, then group into chunks of ~chunk_size chars with overlap
    """
    # Normalize first
    text = normalize_text(text)
    
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_length = len(sentence)
        
        # If adding this sentence exceeds chunk_size and we have content, save chunk
        if current_length + sentence_length > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            # Keep last sentence for overlap
            if overlap > 0 and current_chunk:
                current_chunk = [current_chunk[-1]]
                current_length = len(current_chunk[0])
            else:
                current_chunk = []
                current_length = 0
        
        current_chunk.append(sentence)
        current_length += sentence_length
    
    # Add remaining chunk
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks if chunks else [text]  # Return original if no chunks created


def generate_embeddings(text: str, embedding_version: str = "v1") -> List[float]:
    """
    Generate embeddings for text
    Using a simple deterministic hash-based approach for demo
    In production, use OpenAI, Cohere, or sentence-transformers
    """
    # Create deterministic embedding from text hash
    # This is a MOCK - in production use: openai.Embedding.create() or sentence_transformers
    text_hash = hashlib.sha256(f"{text}{embedding_version}".encode()).digest()
    
    # Convert to 384-dimensional vector (common embedding size)
    embedding = []
    for i in range(0, 384):
        byte_val = text_hash[i % len(text_hash)]
        # Normalize to [-1, 1] range
        embedding.append((byte_val / 127.5) - 1.0)
    
    return embedding


# ==================== API ENDPOINTS ====================

@app.post("/ingest", response_model=IngestResponse)
async def ingest_profiles(request: IngestRequest):
    """
    Ingest candidate profiles with chunking, extraction, and embedding generation
    """
    start_time = time.time()
    
    total_chunks = 0
    documents = []
    embeddings = []
    metadatas = []
    ids = []
    
    for profile in request.profiles:
        # Extract fields using AI
        extracted_fields = extract_fields_with_ai(profile, request.extractionVersion)
        
        # Chunk the bio
        chunks = semantic_chunk_text(profile.bio)
        
        for chunk_idx, chunk in enumerate(chunks):
            # Generate embedding
            embedding = generate_embeddings(chunk, request.embeddingVersion)
            
            # Create unique ID for this chunk
            chunk_id = f"{profile.id}_chunk_{chunk_idx}_{request.embeddingVersion}"
            
            # Prepare metadata
            metadata = {
                "candidate_id": profile.id,
                "candidate_name": profile.name,
                "experience": profile.experience,
                "skills": json.dumps(profile.skills),
                "chunk_index": chunk_idx,
                "total_chunks": len(chunks),
                "embedding_version": request.embeddingVersion,
                "extraction_version": request.extractionVersion,
                "extracted_fields": json.dumps(extracted_fields),
                "ingested_at": datetime.now().isoformat()
            }
            
            documents.append(chunk)
            embeddings.append(embedding)
            metadatas.append(metadata)
            ids.append(chunk_id)
            total_chunks += 1
    
    # Batch insert into ChromaDB
    if documents:
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
    
    time_taken = time.time() - start_time
    
    return IngestResponse(
        profilesIngested=len(request.profiles),
        chunksCreated=total_chunks,
        timeTaken=round(time_taken, 3),
        message=f"Successfully ingested {len(request.profiles)} profiles into {total_chunks} chunks"
    )


@app.get("/search", response_model=SearchResponse)
async def search_profiles(query: str, topK: int = 5):
    """
    Search for candidate profiles using semantic similarity
    """
    start_time = time.time()
    
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    # Generate embedding for query
    query_embedding = generate_embeddings(normalize_text(query))
    
    # Search in ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(topK, 100)
    )
    
    # Format results
    search_results = []
    if results['documents'] and results['documents'][0]:
        for i, doc in enumerate(results['documents'][0]):
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i] if 'distances' in results else 0
            
            # Convert distance to similarity score (cosine similarity)
            # ChromaDB returns L2 distance for cosine space as (1 - cosine_similarity)
            similarity_score = 1.0 - distance
            
            search_results.append(SearchResult(
                chunkText=doc,
                similarityScore=round(similarity_score, 4),
                candidateId=metadata['candidate_id'],
                candidateName=metadata['candidate_name'],
                embeddingVersion=metadata['embedding_version'],
                extractionVersion=metadata['extraction_version'],
                chunkIndex=metadata['chunk_index']
            ))
    
    query_time = time.time() - start_time
    
    return SearchResponse(
        results=search_results,
        queryTime=round(query_time, 3)
    )


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "collection_count": collection.count(),
        "timestamp": datetime.now().isoformat()
    }


@app.delete("/reset")
async def reset_database():
    """Reset the database (for testing)"""
    global collection
    try:
        chroma_client.delete_collection("candidate_profiles")
        collection = chroma_client.create_collection(
            name="candidate_profiles",
            metadata={"hnsw:space": "cosine"}
        )
        return {"message": "Database reset successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==================== MAIN ====================

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Semantic Search Pipeline API...")
    print("📚 Documentation: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)