#!/usr/bin/env bash
# scripts/quality-gate.sh
# Full quality gate: format, lint, test.
#
# Usage:
#   bash scripts/quality-gate.sh [--strict]
#
# Options:
#   --strict  Exit on first failure (default: run all checks)
#
# Returns:
#   0 if all checks pass, 1 otherwise

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"; pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Track failures
FAILURES=0
STRICT=false
COVERAGE=false

# Parse arguments
for arg in "$@"; do
    if [[ "$arg" == "--strict" ]]; then
        STRICT=true
        set -e  # Exit on first failure
    elif [[ "$arg" == "--coverage" ]]; then
        COVERAGE=true
    fi
done

# Helper functions
log_info() {
    echo -e "${BLUE}▶ $1${NC}"
}

log_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

log_error() {
    echo -e "${RED}✗ $1${NC}"
}

section_header() {
    echo ""
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
}

# Change to root directory
cd "$ROOT_DIR"

section_header "Quality Gate"

# ─────────────────────────────────────────────────────────────────────────────
# 1. Format Check (Ruff Format - Black-compatible)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Checking code formatting (ruff format)..."

if python -m ruff format --check . 2>/dev/null; then
    log_success "Format check passed"
else
    log_error "Format check failed"
    echo "   Run 'ruff format .' to fix formatting issues"
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 2. Lint (Ruff - replaces flake8 + isort + pydocstyle)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Running linter (ruff)..."

if RUFF_OUTPUT=$(python -m ruff check . 2>&1); then
    log_success "Ruff check passed"
else
    log_error "Ruff check failed"
    echo "$RUFF_OUTPUT" | head -20
    if echo "$RUFF_OUTPUT" | grep -q "error:"; then
        echo "   Run 'ruff check . --fix' to fix auto-fixable issues"
    fi
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 3. GitHub Actions YAML Validation
# ─────────────────────────────────────────────────────────────────────────────
log_info "Validating GitHub Actions workflows (actionlint)..."

WORKFLOW_DIR="$ROOT_DIR/.github/workflows"
if [[ -d "$WORKFLOW_DIR" ]]; then
    # Check if actionlint is available (try multiple installation paths)
    ACTIONLINT_CMD=""
    if command -v actionlint &> /dev/null; then
        ACTIONLINT_CMD="actionlint"
    elif [[ -f "/usr/local/share/nvm/versions/node/v24.11.1/lib/node_modules/actionlint/actionlint.cjs" ]]; then
        ACTIONLINT_CMD="node /usr/local/share/nvm/versions/node/v24.11.1/lib/node_modules/actionlint/actionlint.cjs"
    elif command -v node &> /dev/null; then
        # Try to find actionlint in npm global path
        ACTIONLINT_PATH=$(npm root -g 2>/dev/null)/actionlint/actionlint.cjs
        if [[ -f "$ACTIONLINT_PATH" ]]; then
            ACTIONLINT_CMD="node $ACTIONLINT_PATH"
        fi
    fi

    if [[ -n "$ACTIONLINT_CMD" ]]; then
        if ACTIONLINT_OUTPUT=$($ACTIONLINT_CMD "$WORKFLOW_DIR"/*.yml 2>&1); then
            log_success "Workflow validation passed (actionlint)"
        else
            log_error "Workflow validation failed (actionlint)"
            echo "$ACTIONLINT_OUTPUT" | head -30
            echo "   Fix workflow syntax/semantics in .github/workflows/"
            FAILURES=$((FAILURES + 1))
            if [[ "$STRICT" == true ]]; then
                exit 1
            fi
        fi
    else
        log_warning "actionlint not installed, skipping workflow validation"
        echo "   Install: npm install -g actionlint"
    fi
else
    log_warning "No workflows directory found, skipping workflow validation"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 4. YAML Linting (yamllint)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Linting YAML files (yamllint)..."

# Check if yamllint is available
if command -v yamllint &> /dev/null; then
    # Lint GitHub Actions workflows
    if [[ -d "$WORKFLOW_DIR" ]]; then
        if YAMLLINT_OUTPUT=$(yamllint "$WORKFLOW_DIR" 2>&1); then
            log_success "YAML lint passed (yamllint)"
        else
            log_error "YAML lint failed (yamllint)"
            echo "$YAMLLINT_OUTPUT" | head -20
            echo "   Install: pip install yamllint"
            echo "   Config: .yamllint"
            FAILURES=$((FAILURES + 1))
            if [[ "$STRICT" == true ]]; then
                exit 1
            fi
        fi
    fi
else
    log_warning "yamllint not installed, skipping YAML linting"
    echo "   Install: pip install yamllint"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 5. Agent Skills Verification
# ─────────────────────────────────────────────────────────────────────────────
log_info "Verifying agent skills in .agents/skills/..."

SKILLS_DIR="$ROOT_DIR/.agents/skills"
VALIDATE_SCRIPT="$ROOT_DIR/.agents/skills/skill-creator/scripts/quick_validate.py"
SKILL_FAILURES=0

if [[ -d "$SKILLS_DIR" ]]; then
    if [[ -f "$VALIDATE_SCRIPT" ]]; then
        SKILL_DIRS=$(find "$SKILLS_DIR" -mindepth 1 -maxdepth 1 -type d 2>/dev/null || true)
        
        if [[ -z "$SKILL_DIRS" ]]; then
            log_warning "No skill directories found in $SKILLS_DIR"
        else
            for skill_dir in $SKILL_DIRS; do
                skill_name=$(basename "$skill_dir")
                
                if python "$VALIDATE_SCRIPT" "$skill_dir" > /dev/null 2>&1; then
                    echo "   ✓ $skill_name"
                else
                    # `|| true`: the validator exits non-zero here, and under
                    # `set -e` the assignment would abort the whole gate.
                    error_msg=$(python "$VALIDATE_SCRIPT" "$skill_dir" 2>&1 || true)
                    log_error "$skill_name: $error_msg"
                    SKILL_FAILURES=$((SKILL_FAILURES + 1))
                fi
            done
            
            if [[ $SKILL_FAILURES -eq 0 ]]; then
                skill_count=$(echo "$SKILL_DIRS" | wc -l)
                log_success "All $skill_count skills verified"
            else
                log_error "$SKILL_FAILURES skill(s) failed verification"
                FAILURES=$((FAILURES + SKILL_FAILURES))
                if [[ "$STRICT" == true ]]; then
                    exit 1
                fi
            fi
        fi
    else
        log_warning "quick_validate.py not found, skipping skills validation"
    fi
else
    log_warning ".agents/skills directory not found"
fi

# ─────────────────────────────────────────────────────────────────────────────
# 6. Type Check (Mypy)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Running type checker (mypy)..."

if MYPY_OUTPUT=$(python -m mypy . --ignore-missing-imports 2>&1); then
    log_success "Type check passed"
else
    log_error "Type check failed"
    echo "$MYPY_OUTPUT" | head -20
    echo "   Fix type errors or add '# type: ignore' with comment"
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 7. Tests (Pytest)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Running tests (pytest)..."

PYTEST_ARGS=(tests/ -v -m "not slow" --tb=short)
if [[ "$COVERAGE" == true ]]; then
    PYTEST_ARGS+=(--cov=src --cov-report=term-missing --cov-report=xml:coverage.xml)
    log_info "Coverage reporting enabled"
fi

if PYTEST_OUTPUT=$(python -m pytest "${PYTEST_ARGS[@]}" 2>&1); then
    log_success "All tests passed"
    if [[ "$COVERAGE" == true ]]; then
        echo "$PYTEST_OUTPUT" | grep -A 100 "TOTAL"
    fi
else
    log_error "Tests failed"
    echo "$PYTEST_OUTPUT" | tail -30
    echo "   Fix failing tests before committing"
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 8. Frontend model metadata integrity (issue #204)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Checking frontend model manifest against bundled artifacts..."

if METADATA_OUTPUT=$(python scripts/generate_frontend_metadata.py --check 2>&1); then
    log_success "Frontend model metadata is up to date"
else
    log_error "Frontend model metadata is stale"
    echo "$METADATA_OUTPUT" | tail -20
    echo "   Regenerate: python scripts/generate_frontend_metadata.py"
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 9. GPU Pool Fallback Chain Simulation
# ─────────────────────────────────────────────────────────────────────────────
log_info "Running GPU pool fallback chain simulation..."

if SIM_OUTPUT=$(python scripts/test_fallback_chain.py 2>&1); then
    log_success "Fallback chain simulation passed"
else
    log_error "Fallback chain simulation failed"
    echo "$SIM_OUTPUT" | tail -20
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# 10. End-to-End Training Pipeline Verification (issue #163 WP8)
# ─────────────────────────────────────────────────────────────────────────────
log_info "Verifying the end-to-end training pipeline (smoke/resume/export/package)..."

if PIPE_OUTPUT=$(python scripts/verify_training_pipeline.py 2>&1); then
    log_success "Training pipeline verification passed"
else
    log_error "Training pipeline verification failed"
    echo "$PIPE_OUTPUT" | tail -30
    FAILURES=$((FAILURES + 1))
    if [[ "$STRICT" == true ]]; then
        exit 1
    fi
fi

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
section_header "Summary"

if [[ $FAILURES -eq 0 ]]; then
    log_success "All quality checks passed!"
    echo ""
    echo "Ready to commit. ✓"
    exit 0
else
    log_error "$FAILURES check(s) failed"
    echo ""
    echo "Fix the issues above before committing."
    echo ""
    echo "Quick fixes:"
    echo "  ruff format .                              # Fix formatting"
    echo "  ruff check . --fix                        # Fix lint issues"
    echo "  pytest tests/ -v                          # Run tests"
    echo ""
    exit 1
fi
