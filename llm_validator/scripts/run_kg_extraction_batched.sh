#!/usr/bin/env bash
# =============================================================================
# run_kg_extraction_batched.sh
#
# Automated batched KG extraction for AVeriTeC topics.
#
# WHAT IT DOES:
#   1. Scans AVERITEC_RAW_BASE for existing raw-data folders (e.g. train_0_999,
#      train_501_to_999, train_900_to_999, etc.) and collects all topic IDs
#      that fall within [START..END].
#   2. Splits those topic IDs into sub-batches of BATCH_SIZE topics each.
#   3. For each sub-batch it:
#      a. Copies the relevant raw JSON files into a temporary sub-batch folder
#         named  batch_<lo>_to_<hi>_raw  inside EXTRACTED_DATA_BASE.
#      b. Runs read_extract_large_json_train on that small folder to produce
#         a train_selected.json in  batch_<lo>_to_<hi>_batch.
#         This avoids the "JSON too large / killed" problem.
#      c. Processes each topic individually (--n i-i) so a single LLM block
#         does not kill the whole sub-batch.
#      d. Uses --skip_existing so already-done topics are silently skipped
#         (safe to re-run after any crash).
#      e. Uses --per_topic_folders so each topic's files go into topic_{i}/
#         subfolder for easy inspection.
#   4. Logs failed/skipped topics to FAILED_LOG.
#
# USAGE:
#   bash llm_validator/scripts/run_kg_extraction_batched.sh
#
# Edit the CONFIGURATION section below before running.
# =============================================================================

set -euo pipefail
#set -euo pipefail   
# `-o pipefail` (catch pipeline errors)
# Removeing `-e` (don't exit on command failures)



# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  ← edit these values
# ─────────────────────────────────────────────────────────────────────────────

# Topic range to process (inclusive on both ends).
START=0
END=1359

# Sub-batch size for JSON extraction.
# Keep this ≤ 200 to avoid the "JSON too large / killed" problem.
# Each sub-batch gets its own small train_selected.json.
BATCH_SIZE=150

# Base directory that contains the raw per-range folders downloaded from
# HuggingFace.  The script will scan ALL subdirectories here.
# Example layout:
#   llm_validator/data/AVeriTeC_2024/
#       train_0_999/          ← raw JSON files (one JSON per topic)
#       train_1000_1200/
#       train_1201_1350/
#       ...
AVERITEC_RAW_BASE="llm_validator/data/Aver2024_qwen" #AVeriTeC_2024"

# Where to write the extracted train_selected.json files and temporary raw
# sub-batch folders.  Sub-batch folders are named:
#   batch_<lo>_to_<hi>_raw    ← symlinks/copies of raw JSON files
#   batch_<lo>_to_<hi>_batch  ← contains train_selected.json
EXTRACTED_DATA_BASE="llm_validator/data"

# Where to write the KG extraction output (all sub-batches share this dir)
KG_OUTPUT_DIR="llm_validator/data/kg_extraction_all"

# Path to the CSV file with claim labels
CLAIMS_LABELS="llm_validator/data/AveriTeC_claim_lable/train_claim_label.csv"

# Number of evidence documents per claim (5 is the recommended value)
EVIDENCE_COUNT=5

# Maximum items to extract per sub-batch JSON
MAX_ITEMS=500000

# Log file for failed topics
FAILED_LOG="llm_validator/scripts/failed_topics.log"
PROGRESS_LOG="llm_validator/scripts/progress_topics.log"
DETAILED_LOG_DIR="llm_validator/scripts/detailed_logs"



# ─────────────────────────────────────────────────────────────────────────────
# HELPER: extract the numeric topic range from a folder name.
# Supports patterns like:
#   train_0_999          → 0  999
#   train_501_to_999     → 501 999
#   train_1201_1350      → 1201 1350
#   train_1201_to_1350   → 1201 1350
# Prints "<lo> <hi>" or empty string if not parseable.
# ─────────────────────────────────────────────────────────────────────────────
parse_range_from_folder() {
    local folder_name="$1"
    local stripped="${folder_name#train_}"
    stripped="${stripped#Train_}"
    stripped="${stripped//_to_/_}"
    local parts
    IFS='_' read -ra parts <<< "$stripped"
    if [[ ${#parts[@]} -ge 2 ]] && [[ "${parts[0]}" =~ ^[0-9]+$ ]] && [[ "${parts[1]}" =~ ^[0-9]+$ ]]; then
        echo "${parts[0]} ${parts[1]}"
    else
        echo ""
    fi
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: check if a topic has already been processed.
# Returns 0 (true) if the topic's output files exist, 1 (false) otherwise.
# We check for the existence of claim_{topic_id}.txt as the marker file.
# ─────────────────────────────────────────────────────────────────────────────
is_topic_already_processed() {
    local topic_id="$1"
    local output_dir="$2"
    local marker_file="${output_dir}/claim_${topic_id}.txt"
    
    if [ -f "$marker_file" ]; then
        return 0  # true - already processed
    else
        return 1  # false - not processed
    fi
}

# ─────────────────────────────────────────────────────────────────────────────
# SCRIPT BODY
# ─────────────────────────────────────────────────────────────────────────────

# Initialize log files (append mode to preserve previous runs)
mkdir -p "$(dirname "$PROGRESS_LOG")"
mkdir -p "$(dirname "$FAILED_LOG")"
mkdir -p "$DETAILED_LOG_DIR"

# Add execution start marker to logs
echo "" >> "$PROGRESS_LOG"
echo "# ============================================================" >> "$PROGRESS_LOG"
echo "# Script Execution Started — $(date)" >> "$PROGRESS_LOG"
echo "# ============================================================" >> "$PROGRESS_LOG"
echo "# Format: TOPIC_ID | STATUS | TIMESTAMP" >> "$PROGRESS_LOG"

echo "" >> "$FAILED_LOG"
echo "# ============================================================" >> "$FAILED_LOG"
echo "# Script Execution Started — $(date)" >> "$FAILED_LOG"
echo "# ============================================================" >> "$FAILED_LOG"
echo "# Format: TOPIC_ID | REASON" >> "$FAILED_LOG"

total_done=0
total_failed=0
total_skipped=0

echo "============================================================"
echo "  Batched KG Extraction"
echo "  Topic range filter : ${START} to ${END}"
echo "  Sub-batch size     : ${BATCH_SIZE}"
echo "  Raw data base      : ${AVERITEC_RAW_BASE}"
echo "  KG output dir      : ${KG_OUTPUT_DIR}"
echo "============================================================"

# ── Step A: Build a map of topic_id → raw_json_file ─────────────────────────
# We scan every raw folder and record which JSON file covers which topic.
# Convention: each file in the raw folder is named <topic_id>.json

if [ ! -d "$AVERITEC_RAW_BASE" ]; then
    echo "ERROR: AVERITEC_RAW_BASE does not exist: ${AVERITEC_RAW_BASE}"
    exit 1
fi

declare -A topic_to_file   # topic_id → absolute path to raw JSON file

echo ""
echo "Scanning raw folders in ${AVERITEC_RAW_BASE} ..."

mapfile -t raw_folders < <(find "$AVERITEC_RAW_BASE" -mindepth 1 -maxdepth 1 -type d | sort)

if [ ${#raw_folders[@]} -eq 0 ]; then
    echo "ERROR: No subdirectories found in ${AVERITEC_RAW_BASE}"
    exit 1
fi

for raw_folder in "${raw_folders[@]}"; do
    folder_name="$(basename "$raw_folder")"

    # Parse the declared range from the folder name (used only for info)
    range_str="$(parse_range_from_folder "$folder_name")"
    if [ -z "$range_str" ]; then
        echo "  [INFO] Skipping folder with unparseable name: ${folder_name}"
        continue
    fi
    folder_lo=$(echo "$range_str" | awk '{print $1}')
    folder_hi=$(echo "$range_str" | awk '{print $2}')

    # Quick range pre-filter: skip folders entirely outside [START..END]
    if (( folder_hi < START || folder_lo > END )); then
        echo "  [SKIP] ${folder_name} (${folder_lo}–${folder_hi}) is outside ${START}–${END}"
        continue
    fi

    echo "  Scanning ${folder_name} (declared range ${folder_lo}–${folder_hi}) ..."

    # Each file in the folder is expected to be named <topic_id>.json
    while IFS= read -r -d '' json_file; do
        filename="$(basename "$json_file")"
        topic_id="${filename%.json}"
        if [[ "$topic_id" =~ ^[0-9]+$ ]]; then
            tid=$((10#$topic_id))   # strip leading zeros
            if (( tid >= START && tid <= END )); then
                topic_to_file[$tid]="$json_file"
            fi
        fi
    done < <(find "$raw_folder" -maxdepth 1 -name "*.json" -print0)
done

total_topics_found=${#topic_to_file[@]}
echo ""
echo "Total topic JSON files found in range [${START}..${END}]: ${total_topics_found}"

if (( total_topics_found == 0 )); then
    echo "No topics found. Check AVERITEC_RAW_BASE and START/END settings."
    exit 1
fi

# Sort topic IDs
mapfile -t sorted_topics < <(for k in "${!topic_to_file[@]}"; do echo "$k"; done | sort -n)

# ── Step B: Split into sub-batches of BATCH_SIZE ─────────────────────────────
echo ""
echo "Splitting ${total_topics_found} topics into sub-batches of ${BATCH_SIZE} ..."

total_batches=$(( (total_topics_found + BATCH_SIZE - 1) / BATCH_SIZE ))
echo "Total sub-batches: ${total_batches}"

batch_idx=0
topic_idx=0
n_topics=${#sorted_topics[@]}

while (( topic_idx < n_topics )); do
    (( batch_idx++ )) || true

    # Collect this sub-batch's topic IDs
    batch_topics=()
    for (( k=0; k<BATCH_SIZE && topic_idx<n_topics; k++, topic_idx++ )); do
        batch_topics+=( "${sorted_topics[$topic_idx]}" )
    done

    batch_lo="${batch_topics[0]}"
    batch_hi="${batch_topics[-1]}"

    echo ""
    echo "══════════════════════════════════════════════════════════"
    echo "  SUB-BATCH ${batch_idx}/${total_batches}: topics ${batch_lo}–${batch_hi}  (${#batch_topics[@]} topics)"
    echo "══════════════════════════════════════════════════════════"

    # Folder names for this sub-batch
    raw_subbatch_dir="${EXTRACTED_DATA_BASE}/batch_${batch_lo}_to_${batch_hi}_raw"
    batch_output_dir="${EXTRACTED_DATA_BASE}/batch_${batch_lo}_to_${batch_hi}_batch"

    # ── Step B1: Assemble a small raw folder for this sub-batch ──
    if [ ! -d "$raw_subbatch_dir" ]; then
        echo "[Step 1] Creating raw sub-batch folder: ${raw_subbatch_dir}"
        mkdir -p "$raw_subbatch_dir"
        for tid in "${batch_topics[@]}"; do
            src_file="${topic_to_file[$tid]}"
            ln -sf "$(realpath "$src_file")" "${raw_subbatch_dir}/$(basename "$src_file")" 2>/dev/null \
                || cp "$src_file" "${raw_subbatch_dir}/$(basename "$src_file")"
        done
        echo "         Linked/copied ${#batch_topics[@]} JSON files."
    else
        echo "[Step 1] Raw sub-batch folder already exists: ${raw_subbatch_dir}"
    fi

    # ── Step B2: Build train_selected.json for this sub-batch ────
    if [ ! -f "${batch_output_dir}/train_selected.json" ]; then
        echo "[Step 2] Building train_selected.json for sub-batch ${batch_lo}–${batch_hi} ..."
        echo "         Source : ${raw_subbatch_dir}"
        echo "         Output : ${batch_output_dir}"
        python -m llm_validator.src.pipeline.0_fever_dataset_selected_data_extraction.read_extract_large_json_train \
            --input  "$raw_subbatch_dir" \
            --output "$batch_output_dir" \
            --max_items "$MAX_ITEMS" \
            || {
                echo "ERROR: JSON extraction failed for sub-batch ${batch_lo}–${batch_hi}. Skipping."
                echo "BATCH_${batch_lo}_${batch_hi} | JSON extraction failed" >> "$FAILED_LOG"
                continue
            }
    else
        echo "[Step 2] train_selected.json already exists for sub-batch ${batch_lo}–${batch_hi}, skipping."
    fi

    train_json="${batch_output_dir}/train_selected.json"

    # ── Step B3: Extract KGs topic by topic ──────────────────────
    echo "[Step 3] Extracting KGs for topics ${batch_lo}–${batch_hi} ..."
    echo "list of topics in this batch: ${batch_topics[@]}"
    echo -n "  Skipping already processed: "
    for tid in "${batch_topics[@]}"; do
        #next_tid=$((tid + 1))
        # Check if topic has already been processed
        if is_topic_already_processed "$tid" "$KG_OUTPUT_DIR"; then
            echo -n "${tid} "
            echo "${tid} | SKIPPED_ALREADY_PROCESSED | $(date '+%Y-%m-%d %H:%M:%S')" >> "$PROGRESS_LOG"
            (( total_skipped++ )) || true
            continue
        fi
        
        echo ""
        echo "  → Topic ${tid} (claim_id=${tid}) ..."
        
        echo "${tid} | STARTED | $(date '+%Y-%m-%d %H:%M:%S')" >> "$PROGRESS_LOG"
        # --n  "${tid}-${next_tid}" \
        python -m llm_validator.src.pipeline.m1_kg_extraction.s1_extract_kg_using_train_evidence_claim \
            --input              "$train_json" \
            --output_dir         "$KG_OUTPUT_DIR" \
            --index     "${tid}" \
            --read_evidence \
            --evidence_count     "$EVIDENCE_COUNT" \
            --read_query \
            > "${DETAILED_LOG_DIR}/topic_${tid}.log" 2>&1 \
            && {
                echo "  ✓ Topic ${tid} done."
                echo "${tid} | COMPLETED | $(date '+%Y-%m-%d %H:%M:%S')" >> "$PROGRESS_LOG"
                (( total_done++ )) || true
            } || {
                echo "  ✗ Topic ${tid} FAILED (LLM block or error). Logging and continuing."
                echo "${tid} | extraction error or LLM content block" >> "$FAILED_LOG"
                (( total_failed++ )) || true
            }
    done
    echo "BATCH_${batch_lo}_${batch_hi} | BATCH_COMPLETED | $(date '+%Y-%m-%d %H:%M:%S')" >> "$PROGRESS_LOG"
done

echo "BATCH_${batch_lo}_${batch_hi} | TOPICS_IN_BATCH: ${#batch_topics[@]} | $(date '+%Y-%m-%d %H:%M:%S')" >> "$PROGRESS_LOG"


echo ""
echo "============================================================"
echo "  FINISHED"
echo "  Topics processed successfully : ${total_done}"
echo "  Topics skipped (already done) : ${total_skipped}"
echo "  Topics failed / blocked       : ${total_failed}"
echo "  Failed topics logged in       : ${FAILED_LOG}"
echo "============================================================"
