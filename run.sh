#!/bin/bash

# VeritasRAG - Truth-Verified RAG Pipeline
# Deployment and management script

set -e

echo "🛡️  VeritasRAG - Truth-Verified RAG"
echo "===================================="
echo ""

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if .env file exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}Warning: .env file not found!${NC}"
    echo "Creating .env from .env.example..."
    cp .env.example .env
    echo -e "${RED}Please edit .env file and add your API keys before running.${NC}"
    exit 1
fi

# Check if API keys are set
if ! grep -qE '^OPENAI_API_KEY=[[:space:]]*$' .env && grep -qE '^OPENAI_API_KEY=' .env; then
    echo -e "${GREEN}✓ Environment file configured${NC}"
else
    echo -e "${RED}✗ Please configure your API keys in .env file${NC}"
    exit 1
fi

# Parse command line arguments
MODE=${1:-local}

case $MODE in
    local)
        echo "Starting application locally..."
        echo ""
        
        # Check if virtual environment exists
        if [ ! -d "venv" ]; then
            echo "Creating virtual environment..."
            python3 -m venv venv
        fi
        
        # Activate virtual environment
        echo "Activating virtual environment..."
        source venv/bin/activate
        
        # Install/update dependencies
        echo "Installing dependencies..."
        pip install -q --upgrade pip
        pip install -q -r requirements.txt
        
        # Create data directories
        mkdir -p data/uploads data/vectordb
        
        # Run Streamlit
        echo ""
        echo -e "${GREEN}Starting Streamlit application...${NC}"
        echo "Access the app at: http://localhost:8501"
        echo ""
        streamlit run src/ui/streamlit_app.py
        ;;
        
    docker)
        echo "Starting application with Docker..."
        echo ""
        
        # Check if Docker is installed
        if ! command -v docker &> /dev/null; then
            echo -e "${RED}Error: Docker is not installed${NC}"
            exit 1
        fi
        
        # Check if docker-compose is installed
        if ! command -v docker-compose &> /dev/null; then
            echo -e "${RED}Error: docker-compose is not installed${NC}"
            exit 1
        fi
        
        # Build and run with docker-compose
        echo "Building Docker image..."
        docker-compose build
        
        echo ""
        echo -e "${GREEN}Starting Docker container...${NC}"
        echo "Access the app at: http://localhost:8501"
        echo ""
        docker-compose up
        ;;
        
    docker-dev)
        echo "Starting application in Docker development mode..."
        echo ""
        
        # Run with volume mounts for hot-reload
        docker-compose up --build
        ;;
        
    stop)
        echo "Stopping Docker containers..."
        docker-compose down
        echo -e "${GREEN}✓ Containers stopped${NC}"
        ;;
        
    clean)
        echo "Cleaning up..."
        
        # Stop containers
        docker-compose down
        
        # Remove virtual environment
        if [ -d "venv" ]; then
            echo "Removing virtual environment..."
            rm -rf venv
        fi
        
        # Clean Python cache
        find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
        find . -type f -name "*.pyc" -delete 2>/dev/null || true
        
        echo -e "${GREEN}✓ Cleanup complete${NC}"
        ;;
        
    test)
        echo "Running tests..."
        source venv/bin/activate 2>/dev/null || true
        pytest tests/ -v
        ;;
        
    *)
        echo "Usage: ./run.sh [MODE]"
        echo ""
        echo "Modes:"
        echo "  local       - Run locally with Python virtual environment (default)"
        echo "  docker      - Run with Docker"
        echo "  docker-dev  - Run with Docker in development mode (hot-reload)"
        echo "  stop        - Stop Docker containers"
        echo "  clean       - Clean up virtual environment and caches"
        echo "  test        - Run tests"
        echo ""
        echo "Examples:"
        echo "  ./run.sh local"
        echo "  ./run.sh docker"
        echo "  ./run.sh stop"
        exit 1
        ;;
esac