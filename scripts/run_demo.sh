#!/bin/bash
# run_demo.sh - Local demo script for outpatient-noshow-optimizer
# Usage: ./scripts/run_demo.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "========================================"
echo "outpatient-noshow-optimizer Demo"
echo "========================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# -----------------------------------------------------------------------------
# Check dependencies
# -----------------------------------------------------------------------------
echo -e "${BLUE}[1/5] Checking dependencies...${NC}"

# Check Python
if ! command -v python &> /dev/null; then
    echo -e "${RED}Python not found. Please install Python 3.10+${NC}"
    exit 1
fi

# Check Node.js
if ! command -v node &> /dev/null; then
    echo -e "${RED}Node.js not found. Please install Node.js 20+${NC}"
    exit 1
fi

echo "✓ Python: $(python --version)"
echo "✓ Node.js: $(node --version)"

# -----------------------------------------------------------------------------
# Install Python dependencies
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[2/5] Installing Python dependencies...${NC}"
cd "$PROJECT_DIR"

pip install -r requirements.txt -q
echo "✓ Python dependencies installed"

# -----------------------------------------------------------------------------
# Install Node.js dependencies
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[3/5] Installing Node.js dependencies...${NC}"
cd "$PROJECT_DIR/typescript"

if [ ! -d "node_modules" ]; then
    npm install
fi
npm run build
echo "✓ Node.js dependencies installed and built"

# -----------------------------------------------------------------------------
# Run demo pipeline
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[4/5] Running demo pipeline...${NC}"
cd "$PROJECT_DIR"

echo ""
echo "Running: npm run cli -- demo"
npm run cli -- demo

# -----------------------------------------------------------------------------
# Show output
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[5/5] Demo output files${NC}"

cd "$PROJECT_DIR"
if [ -d "demo_output" ]; then
    echo ""
    echo "Generated files in demo_output/:"
    ls -lh demo_output/ 2>/dev/null || echo "demo_output is empty"
else
    echo -e "${YELLOW}Warning: demo_output directory not found${NC}"
fi

if [ -d "data/demo_output" ]; then
    echo ""
    echo "Generated files in data/demo_output/:"
    ls -lh data/demo_output/ 2>/dev/null || echo "data/demo_output is empty"
fi

echo ""
echo "========================================"
echo -e "${GREEN}Demo completed successfully!${NC}"
echo ""
echo "Output files:"
echo "  - demo_output/optimal_slots.csv"
echo "  - demo_output/optimal_slots.json"
echo "  - demo_output/noshow_report.html"
echo "  - demo_output/report_summary.json"
echo ""
echo "To start the web dashboard:"
echo "  cd typescript && npm run cli -- serve"
echo "========================================"