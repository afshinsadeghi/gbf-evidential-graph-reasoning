#!/usr/bin/env python3
"""
Helper script to find the array index of a topic ID in a batch JSON file.
This fixes the index mismatch bug where topic IDs were being used as array indices.

Usage:
    python get_topic_index.py <batch_json_file> <topic_id>
    
Returns:
    The array index of the topic, or -1 if not found
"""

import json
import sys

def get_topic_index(batch_json_file, topic_id):
    """
    Find the array index of a topic ID in a batch JSON file.
    Supports both JSON array format and JSONL (JSON Lines) format.
    
    Args:
        batch_json_file: Path to the batch JSON file
        topic_id: The topic ID to search for (as string or int)
    
    Returns:
        The array index (0-based) of the topic, or -1 if not found
    """
    try:
        # Convert topic_id to string for comparison (claim_id is stored as string)
        target_id = str(topic_id)
        
        with open(batch_json_file, 'r') as f:
            # Try to load as JSON array first
            try:
                data = json.load(f)
                # Search for the topic in array
                for i, item in enumerate(data):
                    if 'claim_id' in item and str(item['claim_id']) == target_id:
                        return i
            except json.JSONDecodeError:
                # If that fails, try JSONL format (one JSON object per line)
                f.seek(0)
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        if 'claim_id' in item and str(item['claim_id']) == target_id:
                            return i
                    except json.JSONDecodeError:
                        continue
        
        # Topic not found
        return -1
        
    except FileNotFoundError:
        print(f"ERROR: File not found: {batch_json_file}", file=sys.stderr)
        return -1
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return -1

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python get_topic_index.py <batch_json_file> <topic_id>", file=sys.stderr)
        sys.exit(1)
    
    batch_json_file = sys.argv[1]
    topic_id = sys.argv[2]
    
    # Print what we're looking for (to stderr so it doesn't interfere with the index output)
    print(f"Looking for topic_id={topic_id} in {batch_json_file}", file=sys.stderr)
    
    index = get_topic_index(batch_json_file, topic_id)
    
    if index >= 0:
        print(f"Found topic_id={topic_id} at array index={index}", file=sys.stderr)
        print(index)  # Output the index to stdout for the script to capture
        sys.exit(0)
    else:
        print(f"ERROR: Topic {topic_id} not found in {batch_json_file}", file=sys.stderr)
        sys.exit(1)
