#!/usr/bin/env python3
"""
Test script for the Gemma Organizational Support API
"""

import requests
import json

# API base URL
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            print("✅ Health check passed")
            print(f"Response: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running.")

def test_predict(query, max_length=200, temperature=0.7):
    """Test the predict endpoint"""
    try:
        payload = {
            "query": query,
            "max_length": max_length,
            "temperature": temperature
        }

        response = requests.post(f"{BASE_URL}/predict", json=payload)

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Query: {query}")
            print(f"✅ Response: {result['response']}")
            print("-" * 50)
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"Error: {response.text}")

    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running.")

def test_batch_predict(queries):
    """Test the batch predict endpoint"""
    try:
        payload = {
            "queries": queries,
            "max_length": 150,
            "temperature": 0.7
        }

        response = requests.post(f"{BASE_URL}/batch_predict", json=payload)

        if response.status_code == 200:
            result = response.json()
            print("✅ Batch prediction successful:")
            for item in result["responses"]:
                print(f"Q: {item['query']}")
                print(f"A: {item['response']}")
                print("-" * 30)
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            print(f"Error: {response.text}")

    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running.")

if __name__ == "__main__":
    print("Testing Gemma Organizational Support API")
    print("=" * 50)

    # Test health check
    test_health_check()
    print()

    # Test individual queries
    test_queries = [
        "How do I request time off?",
        "What's the company policy on remote work?",
        "How can I access the benefits portal?",
        "What should I do if I have a workplace safety concern?",
        "How do I enroll in training courses?"
    ]

    print("Testing individual predictions:")
    for query in test_queries:
        test_predict(query)

    print("\nTesting batch prediction:")
    batch_queries = [
        "How do I submit expenses?",
        "What are the office hours?",
        "How do I update my contact info?"
    ]
    test_batch_predict(batch_queries)