"""
Test script for the Semantic Search Pipeline API
Run this after starting the API server
"""

import requests
import json
from typing import List, Dict

# API Base URL
BASE_URL = "http://localhost:8000"

# Sample candidate profiles
SAMPLE_PROFILES = [
    {
        "id": "candidate_001",
        "name": "Sarah Chen",
        "experience": "5 years",
        "skills": ["Python", "Machine Learning", "TensorFlow", "AWS"],
        "bio": """Sarah is a Senior Machine Learning Engineer with 5 years of experience 
        building production ML systems. She specializes in natural language processing 
        and computer vision. Sarah has led multiple projects deploying models to AWS, 
        achieving 99.9% uptime. She holds a Master's degree in Computer Science from MIT. 
        Her recent work includes building recommendation systems for e-commerce platforms 
        and developing chatbots using large language models."""
    },
    {
        "id": "candidate_002",
        "name": "James Rodriguez",
        "experience": "8 years",
        "skills": ["JavaScript", "React", "Node.js", "GraphQL", "Docker"],
        "bio": """James is a Full Stack Developer with 8 years of experience in web 
        development. He has extensive experience with React and Node.js, building scalable 
        microservices architectures. James has worked at both startups and large enterprises, 
        leading teams of 5-10 developers. He is passionate about DevOps practices and has 
        implemented CI/CD pipelines using Docker and Kubernetes. Bachelor's degree in 
        Software Engineering."""
    },
    {
        "id": "candidate_003",
        "name": "Priya Sharma",
        "experience": "3 years",
        "skills": ["Data Science", "Python", "SQL", "Tableau", "Statistics"],
        "bio": """Priya is a Data Scientist with 3 years of experience analyzing complex 
        datasets to drive business insights. She excels at statistical modeling and 
        data visualization using Python and Tableau. Priya has worked extensively with 
        SQL databases and has experience with A/B testing and experimental design. 
        She recently completed projects in customer segmentation and churn prediction 
        for SaaS companies. Master's degree in Statistics."""
    },
    {
        "id": "candidate_004",
        "name": "Michael O'Brien",
        "experience": "10 years",
        "skills": ["Java", "Spring Boot", "Microservices", "Kafka", "PostgreSQL"],
        "bio": """Michael is a Senior Backend Engineer with 10 years of experience building 
        enterprise-scale systems. He specializes in Java and Spring Boot, designing 
        microservices architectures that handle millions of requests per day. Michael has 
        deep expertise in distributed systems, message queues like Kafka, and database 
        optimization. He has mentored junior engineers and established best practices 
        for code quality and testing. Bachelor's degree in Computer Engineering."""
    },
    {
        "id": "candidate_005",
        "name": "Emily Watson",
        "experience": "4 years",
        "skills": ["Mobile Development", "Swift", "Kotlin", "React Native", "Firebase"],
        "bio": """Emily is a Mobile Developer with 4 years of experience building iOS and 
        Android applications. She is proficient in Swift, Kotlin, and React Native, 
        having shipped apps with over 1 million downloads. Emily focuses on creating 
        smooth user experiences and has expertise in mobile UI/UX design. She has 
        integrated various APIs and backend services, including Firebase and REST APIs. 
        Recent projects include fitness tracking apps and social networking platforms."""
    }
]


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def test_health_check():
    """Test the health check endpoint"""
    print_section("1. Testing Health Check")
    
    response = requests.get(f"{BASE_URL}/health")
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Health Check Passed")
        print(f"   Status: {data['status']}")
        print(f"   Collection Count: {data['collection_count']}")
        print(f"   Timestamp: {data['timestamp']}")
    else:
        print(f"❌ Health Check Failed: {response.status_code}")


def test_ingest(profiles: List[Dict], embedding_version: str = "v1", 
                extraction_version: str = "v1"):
    """Test the ingest endpoint"""
    print_section(f"2. Testing Ingest (embedding={embedding_version}, extraction={extraction_version})")
    
    payload = {
        "profiles": profiles,
        "embeddingVersion": embedding_version,
        "extractionVersion": extraction_version
    }
    
    response = requests.post(f"{BASE_URL}/ingest", json=payload)
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Ingest Successful")
        print(f"   Profiles Ingested: {data['profilesIngested']}")
        print(f"   Chunks Created: {data['chunksCreated']}")
        print(f"   Time Taken: {data['timeTaken']}s")
        print(f"   Message: {data['message']}")
        return data
    else:
        print(f"❌ Ingest Failed: {response.status_code}")
        print(f"   Error: {response.text}")
        return None


def test_search(query: str, top_k: int = 5):
    """Test the search endpoint"""
    print_section(f"3. Testing Search: '{query}'")
    
    params = {
        "query": query,
        "topK": top_k
    }
    
    response = requests.get(f"{BASE_URL}/search", params=params)
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Search Successful")
        print(f"   Query Time: {data['queryTime']}s")
        print(f"   Results Found: {len(data['results'])}\n")
        
        for i, result in enumerate(data['results'], 1):
            print(f"   Result #{i}:")
            print(f"   - Candidate: {result['candidateName']} (ID: {result['candidateId']})")
            print(f"   - Similarity Score: {result['similarityScore']:.4f}")
            print(f"   - Chunk Index: {result['chunkIndex']}")
            print(f"   - Embedding Version: {result['embeddingVersion']}")
            print(f"   - Text Preview: {result['chunkText'][:150]}...")
            print()
        
        return data
    else:
        print(f"❌ Search Failed: {response.status_code}")
        print(f"   Error: {response.text}")
        return None


def test_multiple_searches():
    """Test multiple search queries"""
    queries = [
        "machine learning and NLP experience",
        "backend developer with microservices",
        "mobile app development iOS Android",
        "data analysis and visualization",
        "cloud computing AWS experience"
    ]
    
    for query in queries:
        test_search(query, top_k=3)


def test_versioning():
    """Test embedding and extraction versioning"""
    print_section("4. Testing Versioning")
    
    # Ingest with v1
    print("\n📦 Ingesting with v1...")
    test_ingest(SAMPLE_PROFILES[:2], embedding_version="v1", extraction_version="v1")
    
    # Ingest with v2
    print("\n📦 Ingesting with v2...")
    test_ingest(SAMPLE_PROFILES[:2], embedding_version="v2", extraction_version="v2")
    
    # Search should return results from both versions
    print("\n🔍 Searching across versions...")
    test_search("machine learning", top_k=5)


def reset_database():
    """Reset the database"""
    print_section("Resetting Database")
    
    response = requests.delete(f"{BASE_URL}/reset")
    
    if response.status_code == 200:
        print(f"✅ Database Reset Successful")
    else:
        print(f"❌ Reset Failed: {response.status_code}")


def run_full_test_suite():
    """Run the complete test suite"""
    print("\n" + "=" * 70)
    print("  🧪 SEMANTIC SEARCH PIPELINE - FULL TEST SUITE")
    print("=" * 70)
    
    try:
        # 1. Health Check
        test_health_check()
        
        # 2. Ingest profiles
        ingest_result = test_ingest(SAMPLE_PROFILES)
        
        if not ingest_result:
            print("\n❌ Ingest failed, stopping tests")
            return
        
        # 3. Run multiple searches
        test_multiple_searches()
        
        # 4. Test versioning
        test_versioning()
        
        # Final stats
        print_section("📊 Final Statistics")
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"Total chunks in database: {data['collection_count']}")
        
        print("\n✅ All tests completed successfully!")
        
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Cannot connect to API server")
        print("   Make sure the API is running on http://localhost:8000")
        print("   Start it with: python <api_filename>.py")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")


if __name__ == "__main__":
    # Uncomment to reset database before testing
    # reset_database()
    
    run_full_test_suite()