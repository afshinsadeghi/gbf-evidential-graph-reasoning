#!/usr/bin/env python3
"""
Diagnostic script to check which topic IDs are in each batch JSON file
and identify the index mismatch issue.
"""

import json
import os
import sys

def check_batch_file(batch_file):
    """Check a batch file and report its contents."""
    try:
        with open(batch_file, 'r') as f:
            data = json.load(f)
        
        print(f'\n{"="*70}')
        print(f'Batch file: {batch_file}')
        print(f'Total items in batch: {len(data)}')
        print(f'{"="*70}')
        
        # Collect all claim IDs
        claim_ids = []
        for i, item in enumerate(data):
            if 'claim_id' in item:
                claim_ids.append((i, item['claim_id']))
        
        if claim_ids:
            print(f'\nFirst 10 entries:')
            for idx, (i, cid) in enumerate(claim_ids[:10]):
                print(f'  Index {i:3d}: claim_id = {cid}')
            
            if len(claim_ids) > 10:
                print(f'\nLast 5 entries:')
                for i, cid in claim_ids[-5:]:
                    print(f'  Index {i:3d}: claim_id = {cid}')
            
            print(f'\nClaim ID range: {claim_ids[0][1]} to {claim_ids[-1][1]}')
            
            # Check for specific topics 95-106
            topics_95_106 = [(i, cid) for i, cid in claim_ids if 95 <= int(cid) <= 106]
            if topics_95_106:
                print(f'\nTopics 95-106 found in this batch:')
                for i, cid in topics_95_106:
                    print(f'  Topic {cid} is at index {i}')
            else:
                print(f'\nTopics 95-106 NOT found in this batch')
        
        return claim_ids
        
    except FileNotFoundError:
        print(f'ERROR: File not found: {batch_file}')
        return None
    except json.JSONDecodeError as e:
        print(f'ERROR: Invalid JSON in {batch_file}: {e}')
        return None
    except Exception as e:
        print(f'ERROR: {e}')
        return None

def main():
    base_dir = 'llm_validator/data'
    
    # Check all batch files
    batch_files = [
        f'{base_dir}/batch_0_to_149_batch/train_selected.json',
        f'{base_dir}/batch_150_to_299_batch/train_selected.json',
    ]
    
    print('='*70)
    print('BATCH FILE DIAGNOSTIC REPORT')
    print('='*70)
    print('\nThis script checks which topic IDs are actually in each batch JSON file.')
    print('The issue: The batch script passes topic ID as --index, but the extraction')
    print('script uses it as an array index, not a topic ID lookup.')
    
    all_results = {}
    for batch_file in batch_files:
        if os.path.exists(batch_file):
            result = check_batch_file(batch_file)
            if result:
                all_results[batch_file] = result
    
    # Summary
    print(f'\n{"="*70}')
    print('SUMMARY')
    print(f'{"="*70}')
    
    # Find where topics 95-106 actually are
    print('\nLooking for topics 95-106 across all batches:')
    found_any = False
    for batch_file, claim_ids in all_results.items():
        topics_95_106 = [(i, cid) for i, cid in claim_ids if 95 <= int(cid) <= 106]
        if topics_95_106:
            found_any = True
            print(f'\n  In {batch_file}:')
            for i, cid in topics_95_106:
                print(f'    Topic {cid} -> Index {i}')
    
    if not found_any:
        print('  Topics 95-106 were NOT found in any checked batch files!')
        print('  They may be in a different batch or not yet extracted.')
    
    print(f'\n{"="*70}')
    print('CONCLUSION')
    print(f'{"="*70}')
    print('\nThe batch script needs to:')
    print('1. Look up the actual INDEX of each topic ID in the batch JSON')
    print('2. Pass that index to the extraction script, not the topic ID itself')
    print('\nAlternatively, the extraction script could be modified to search')
    print('for the topic by ID rather than using the --index as an array position.')
    print()

if __name__ == '__main__':
    main()
