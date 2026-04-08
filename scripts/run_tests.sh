#!/bin/bash
# run_tests.sh - Local test script for outpatient-noshow-optimizer
# Usage: ./scripts/run_tests.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "========================================"
echo "outpatient-noshow-optimizer Test Suite"
echo "========================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

failed=0

# -----------------------------------------------------------------------------
# Python Tests
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[1/2] Running Python tests...${NC}"
cd "$PROJECT_DIR"

# Install dependencies if needed
if ! pip show pytest > /dev/null 2>&1; then
    echo "Installing pytest and test dependencies..."
    pip install pytest pytest-cov
fi

# Run pytest with coverage
python -m pytest tests/ -v --cov=src/python --cov-report=term-missing --cov-report=html
pytest_result=$?

if [ $pytest_result -eq 0 ]; then
    echo -e "${GREEN}✓ Python tests passed${NC}"
else
    echo -e "${RED}✗ Python tests failed${NC}"
    failed=1
fi

# -----------------------------------------------------------------------------
# Node.js Tests
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}[2/2] Running Node.js tests...${NC}"
cd "$PROJECT_DIR/typescript"

# Install dependencies if needed
if [ ! -d "node_modules" ]; then
    echo "Installing Node.js dependencies..."
    npm install
fi

# Build TypeScript first
npm run build
build_result=$?
if [ $build_result -ne 0 ]; then
    echo -e "${RED}✗ TypeScript build failed${NC}"
    failed=1
fi

# Run jest tests
npm test
jest_result=$?

if [ $jest_result -eq 0 ]; then
    echo -e "${GREEN}✓ Node.js tests passed${NC}"
else
    echo -e "${RED}✗ Node.js tests failed${NC}"
    failed=1
fi

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo ""
echo "========================================"
if [ $failed -eq 0 ]; then
    echo -e "${GREEN}All tests passed!${NC}"
    echo "========================================"
    exit 0
else
    echo -e "${RED}Some tests failed!${NC}"
    echo "========================================"
    exit 1
fi