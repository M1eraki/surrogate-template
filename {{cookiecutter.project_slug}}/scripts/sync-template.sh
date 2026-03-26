#!/usr/bin/env bash
#
# Template sync helper — re-renders the template at the latest commit and
# merges the delta into your current branch.
#
# Usage:
#   ./sync-template.sh              # Check for updates (dry run)
#   ./sync-template.sh --merge      # Update template-sync and merge
#   ./sync-template.sh --help       # Show this help
#

set -euo pipefail

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_header()  { echo -e "${BLUE}===================================================${NC}"; echo -e "${BLUE}$1${NC}"; echo -e "${BLUE}===================================================${NC}"; }
print_success() { echo -e "${GREEN}✅ $1${NC}"; }
print_info()    { echo -e "${BLUE}ℹ️  $1${NC}"; }
print_warning() { echo -e "${YELLOW}⚠️  $1${NC}"; }
print_error()   { echo -e "${RED}❌ $1${NC}"; }

# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------
METADATA_FILE=".cookiecutter-metadata.json"

check_metadata() {
    if [ ! -f "$METADATA_FILE" ]; then
        print_error "Metadata file not found: $METADATA_FILE"
        print_info "This project may not have been generated from the cookiecutter template."
        exit 1
    fi
}

# Read a top-level key from the metadata JSON.
# Falls back to grep+sed when jq is unavailable.
read_meta() {
    local key="$1"
    if command -v jq &>/dev/null; then
        jq -r ".$key // empty" "$METADATA_FILE"
    else
        grep "\"$key\"" "$METADATA_FILE" \
            | sed 's/.*: "\(.*\)".*/\1/' \
            | head -1
    fi
}

# Read a key nested under cookiecutter_context.
# Falls back to the flat top-level format produced by older hook versions.
read_context() {
    local key="$1"
    local val=""
    if command -v jq &>/dev/null; then
        val=$(jq -r ".cookiecutter_context.$key // empty" "$METADATA_FILE")
        # Old metadata: flat keys at top level
        if [ -z "$val" ]; then
            val=$(jq -r ".$key // empty" "$METADATA_FILE")
        fi
    else
        # Try nested block first
        val=$(awk '/"cookiecutter_context"/,/^\s*\}/' "$METADATA_FILE" \
            | grep "\"$key\"" \
            | sed 's/.*: "\(.*\)".*/\1/' \
            | head -1)
        # Fall back to flat format
        if [ -z "$val" ]; then
            val=$(grep "\"$key\"" "$METADATA_FILE" \
                | sed 's/.*: "\(.*\)".*/\1/' \
                | head -1)
        fi
    fi
    echo "$val"
}

# Write a new template_sha into the metadata file in-place.
update_meta_sha() {
    local new_sha="$1"
    if command -v jq &>/dev/null; then
        local tmp
        tmp=$(mktemp)
        jq --arg sha "$new_sha" '.template_sha = $sha' "$METADATA_FILE" > "$tmp"
        mv "$tmp" "$METADATA_FILE"
    else
        sed -i.bak "s/\"template_sha\": \"[^\"]*\"/\"template_sha\": \"$new_sha\"/" \
            "$METADATA_FILE"
        rm -f "${METADATA_FILE}.bak"
    fi
}

load_metadata() {
    TEMPLATE_REPO=$(read_meta "template_repo")
    TEMPLATE_BRANCH=$(read_meta "template_branch")
    STORED_SHA=$(read_meta "template_sha")

    PROJECT_SLUG=$(read_context "project_slug")
    PROJECT_NAME=$(read_context "project_name")
    PROJECT_YEAR=$(read_context "project_year")
    START_VERSION=$(read_context "start_version")
    AUTHOR_NAME=$(read_context "author_name")
    AUTHOR_EMAIL=$(read_context "author_email")
    DESCRIPTION=$(read_context "description")

    if [ -z "$TEMPLATE_REPO" ]; then
        print_error "template_repo is not set in $METADATA_FILE"
        print_info "Set it manually: edit $METADATA_FILE and add" \
                   "\"template_repo\": \"<your-template-repo-url>\""
        exit 1
    fi
    if [ -z "$TEMPLATE_BRANCH" ]; then
        print_error "template_branch is not set in $METADATA_FILE"
        print_info "Set it manually: edit $METADATA_FILE and add" \
                   "\"template_branch\": \"<branch-name>\""
        exit 1
    fi
    if [ -z "$PROJECT_SLUG" ]; then
        print_error "cookiecutter_context.project_slug not set in $METADATA_FILE"
        exit 1
    fi
}

# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------
check_git_clean() {
    if ! git diff --quiet || ! git diff --cached --quiet; then
        print_warning "Working directory has uncommitted changes."
        print_info "Stash or commit your changes before syncing."
        exit 1
    fi
}

ensure_template_remote() {
    if ! git remote get-url template &>/dev/null; then
        print_info "Adding template remote: $TEMPLATE_REPO"
        git remote add template "$TEMPLATE_REPO"
    fi
}

fetch_template() {
    print_info "Fetching template remote (branch: $TEMPLATE_BRANCH)..."
    if ! git fetch template "$TEMPLATE_BRANCH" 2>&1; then
        print_error "Failed to fetch template remote."
        print_info "Check access to: $TEMPLATE_REPO"
        exit 1
    fi
    print_success "Template fetched."
}

get_new_sha() {
    git rev-parse "template/$TEMPLATE_BRANCH"
}

# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
check_cookiecutter() {
    if ! command -v cookiecutter &>/dev/null; then
        print_error "cookiecutter is not installed / not on PATH."
        print_info "Install it with: pip install cookiecutter"
        exit 1
    fi
}

render_template() {
    local template_sha="$1"
    local render_dir="$2"   # output goes here: render_dir/<project_slug>/

    local archive_dir
    archive_dir=$(mktemp -d)
    trap 'rm -rf "$archive_dir"' RETURN

    print_info "Checking out template at $template_sha..."
    git archive "$template_sha" | tar -x -C "$archive_dir"

    print_info "Rendering template with cookiecutter..."
    cookiecutter "$archive_dir" \
        --no-input \
        --output-dir "$render_dir" \
        project_name="$PROJECT_NAME" \
        project_slug="$PROJECT_SLUG" \
        project_year="$PROJECT_YEAR" \
        start_version="$START_VERSION" \
        author_name="$AUTHOR_NAME" \
        author_email="$AUTHOR_EMAIL" \
        description="$DESCRIPTION" \
        template_repo="$TEMPLATE_REPO" \
        template_branch="$TEMPLATE_BRANCH"

    print_success "Template rendered."
}

# ---------------------------------------------------------------------------
# template-sync branch management
# ---------------------------------------------------------------------------
ensure_template_sync_branch() {
    if ! git rev-parse --verify template-sync &>/dev/null; then
        print_warning "template-sync branch does not exist."
        print_info "Creating it from the initial commit of main..."
        local initial_commit
        initial_commit=$(git rev-list --max-parents=0 HEAD)
        git branch template-sync "$initial_commit"
        print_success "template-sync branch created."
    fi
}

apply_rendered_to_sync_branch() {
    local rendered_root="$1"   # path to <render_dir>/<project_slug>/
    local new_sha="$2"
    local original_branch
    original_branch=$(git rev-parse --abbrev-ref HEAD)

    git checkout template-sync

    # Replace all tracked files with the rendered output.
    # Keep .git and .cookiecutter-metadata.json untouched.
    git ls-files -z | xargs -0 git rm -f --quiet

    rsync -a --exclude='.git' "$rendered_root/" .

    # Update metadata SHA on the template-sync branch.
    update_meta_sha "$new_sha"

    git add -A
    if git diff --cached --quiet; then
        print_info "No changes to template-sync after rendering."
        git checkout "$original_branch"
        return 1   # signal: nothing changed
    fi

    git commit -m "chore: Sync template to ${new_sha:0:12}"
    print_success "template-sync updated."
    git checkout "$original_branch"
    return 0
}

# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
show_usage() {
    cat <<EOF
${BLUE}Cookiecutter Template Sync${NC}

${YELLOW}Usage:${NC}
  $0 [OPTIONS]

${YELLOW}Options:${NC}
  --check              Fetch and compare, do not modify anything (default)
  --merge              Re-render template, update template-sync, merge into
                       current branch
  --status             Show branch and metadata status
  --help               Show this help

${YELLOW}Workflow:${NC}
  1. $0 --check          (inspect what changed in the template)
  2. $0 --merge          (apply changes; resolve conflicts if any)
  3. Review, test, push

${YELLOW}How it works:${NC}
  template-sync is a local branch rooted at your project's initial commit.
  Each sync re-renders the template at the new SHA and commits the result to
  template-sync. Merging template-sync into your branch shows only the delta
  since the version you were initialised from.
EOF
}

cmd_check() {
    print_header "Checking for Template Updates"
    print_info "Template: $TEMPLATE_REPO  branch: $TEMPLATE_BRANCH"
    echo ""

    ensure_template_remote
    fetch_template

    local new_sha
    new_sha=$(get_new_sha)

    if [ "$new_sha" = "$STORED_SHA" ]; then
        print_success "Already up to date (SHA: ${new_sha:0:12})."
        exit 0
    fi

    print_warning "New template commits available."
    echo ""
    echo -e "${YELLOW}Changes since your version (${STORED_SHA:0:12}):${NC}"
    git log --oneline --graph \
        "${STORED_SHA}..template/${TEMPLATE_BRANCH}" 2>/dev/null \
        | head -20 \
        || git log --oneline "template/$TEMPLATE_BRANCH" | head -20
    echo ""
    print_info "Run:  $0 --merge  to apply these changes."
}

cmd_merge() {
    print_header "Syncing Template Updates"

    if [ -z "$STORED_SHA" ]; then
        print_error "template_sha is not set in $METADATA_FILE"
        print_info "Set it manually: edit $METADATA_FILE and add" \
                   "\"template_sha\": \"<last-synced-commit-sha>\""
        print_info "Use the full 40-character SHA of the template commit" \
                   "your project was last synced with."
        exit 1
    fi

    check_git_clean
    check_cookiecutter
    ensure_template_remote
    fetch_template

    local new_sha
    new_sha=$(get_new_sha)

    if [ "$new_sha" = "$STORED_SHA" ]; then
        print_success "Already up to date (SHA: ${new_sha:0:12}). Nothing to do."
        exit 0
    fi

    print_info "New SHA: ${new_sha:0:12}  (was: ${STORED_SHA:0:12})"

    echo ""
    local COMMIT_LOG
    COMMIT_LOG=$(git log --oneline --reverse \
        "${STORED_SHA}..template/${TEMPLATE_BRANCH}" 2>/dev/null) || true

    if [ -n "$COMMIT_LOG" ]; then
        echo -e "${YELLOW}Commits since last sync (${STORED_SHA:0:12}):${NC}"
        echo "$COMMIT_LOG"
    else
        print_info "No commit messages available (SHA range may be invalid)."
    fi

    echo ""
    local answer
    read -rp "Do you want to perform the update? (yes/no): " answer
    answer=$(printf '%s' "$answer" | tr '[:upper:]' '[:lower:]')
    case "$answer" in
        yes|y) ;;
        *)
            print_info "Update aborted by user."
            exit 0
            ;;
    esac

    local render_dir
    render_dir=$(mktemp -d)
    trap 'rm -rf "$render_dir"' EXIT

    render_template "$new_sha" "$render_dir"

    local rendered_root="$render_dir/$PROJECT_SLUG"
    if [ ! -d "$rendered_root" ]; then
        print_error "Rendered output not found at: $rendered_root"
        exit 1
    fi

    ensure_template_sync_branch

    local current_branch
    current_branch=$(git rev-parse --abbrev-ref HEAD)

    if apply_rendered_to_sync_branch "$rendered_root" "$new_sha"; then
        # Guarantee metadata is updated on the working branch prior to merge.
        update_meta_sha "$new_sha"

        echo ""
        print_info "Merging template-sync into $current_branch..."
        local MERGE_SUBJECT="Merging of template into repository (${STORED_SHA:0:12} -> ${new_sha:0:12})"
        local MERGE_BODY=""
        if [ -n "$COMMIT_LOG" ]; then
            MERGE_BODY="$COMMIT_LOG"
        fi

        # Create the merge commit first, then rewrite its message only after
        # the merge has succeeded so conflict resolution does not leave behind
        # a misleading history entry.
        local merge_args=(git merge --no-ff --no-edit template-sync)

        if "${merge_args[@]}"; then
            if git ls-files --error-unmatch "$METADATA_FILE" >/dev/null 2>&1; then
                git add "$METADATA_FILE"
            else
                print_info "$METADATA_FILE is not tracked; skipping metadata add."
            fi

            local amend_args=(git commit --amend -m "$MERGE_SUBJECT")
            if [ -n "$MERGE_BODY" ]; then
                amend_args+=(-m "$MERGE_BODY")
            fi

            if "${amend_args[@]}"; then
                :
            else
                print_error "Failed to amend merge commit message."
                exit 1
            fi
            print_success "Merge complete. Template SHA updated to ${new_sha:0:12}."
            echo ""
            print_info "Next steps:"
            echo "  1. Review the changes"
            echo "  2. Run tests"
            echo "  3. Push when ready"
        else
            print_warning "Merge conflicts detected. Template SHA updated to ${new_sha:0:12} in metadata."
            echo ""
            print_info "Resolve conflicts, then:"
            echo "  1. git add <resolved-files>"
            echo "  2. git commit"
            echo ""
            print_info "After resolving, verify that template_sha in"
            print_info "$METADATA_FILE is set to: $new_sha"
            exit 1
        fi
    else
        print_info "template-sync is identical to current project — nothing merged."
    fi
}

cmd_status() {
    print_header "Template Sync Status"

    print_info "Template: $TEMPLATE_REPO  branch: $TEMPLATE_BRANCH"
    sha="${STORED_SHA:-<not set>}"
    print_info "Stored template SHA: ${sha:0:12}"
    echo ""
    echo -e "${YELLOW}Git branches:${NC}"
    git branch -vv | sed 's/^/  /'
    echo ""

    if git rev-parse --verify template-sync &>/dev/null; then
        local behind ahead
        behind=$(git rev-list --count HEAD..template-sync 2>/dev/null || echo "?")
        ahead=$(git rev-list --count template-sync..HEAD 2>/dev/null || echo "?")
        print_success "template-sync exists"
        echo "  Current branch is $behind commit(s) behind template-sync"
        echo "  Current branch is $ahead commit(s) ahead of template-sync"
    else
        print_warning "template-sync branch not found"
    fi
}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
main() {
    local cmd="${1:---check}"

    check_metadata
    load_metadata

    case "$cmd" in
        --check)   cmd_check ;;
        --merge)   cmd_merge ;;
        --status)  cmd_status ;;
        --help)    show_usage ;;
        *)
            print_error "Unknown option: $cmd"
            echo ""
            show_usage
            exit 1
            ;;
    esac
}

main "$@"
