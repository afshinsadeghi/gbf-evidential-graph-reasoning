import csv

def analyse_PUBHEALTH_tsv(file_path):
    """
    ARGs:
        file_path: Path to the PUBHEALTH tsv file
    """
    with open(file_path, 'r', newline='') as f:
        tsv_reader = csv.reader(f, delimiter='\t')
        keys = next(tsv_reader)  # Get the header row
        print(f"Header keys: {keys}")
        data = []
        for row in tsv_reader:
            if len(row) != len(keys):
                # Skip rows that don't match the number of columns in the header
                continue
            row_dic = {}
            for col in range(len(keys)):
                row_dic[keys[col]] = row[col] 
            data.append(row_dic)
    #print(f"First few entries: {data[:3]}")
    total_claims = len(data)
    print(f"Total claims: {total_claims}")
    # Count different label types - PUBHEALTH uses different label values than expected
    supported_claims = sum(1 for item in data if item.get('label',None) == 'true')
    refuted_claims = sum(1 for item in data if item.get('label', None) == 'false')
    not_enough_info_claims = sum(1 for item in data if item.get('label',None) == 'unproven')
    conflicting = sum(1 for item in data if item.get('label',None) == "mixture")
    labels = set([item.get('label',None) for item in data])
    stats = {
        'labels': labels,
        'total_claims': total_claims,
        'supported_claims': supported_claims,
        'refuted_claims': refuted_claims,
        'not_enough_info_claims': not_enough_info_claims,
        'conflicting': conflicting
    }    
    return stats

def main():
    sum_all = 0
    for file_name in ['train.tsv', 'dev.tsv', 'test.tsv']:
        file_path = 'llm_validator/data/PUBHEALTH/' + file_name # can be test and dev and train
        try:
            stats = analyse_PUBHEALTH_tsv(file_path)
            print(f"\n{file_name}")
            print(f"PUBHEALTH labels: {stats['labels']}")
            print("PUBHEALTH Dataset Statistics:")
            print(f"Total Claims: {stats['total_claims']}")
            print(f"Supported Claims: {stats['supported_claims']}")
            print(f"Refuted Claims: {stats['refuted_claims']}")
            print(f"Not Enough Info Claims: {stats['not_enough_info_claims']}")
            print(f"Conflicting Claims: {stats['conflicting']}")
            sum_all += stats['total_claims']
        except FileNotFoundError:
            print(f"File not found: {file_path}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    print(f"\nTotal claims across all files: {sum_all}")

if __name__ == "__main__":
    main()   

# run it like : python llm_validator/src/dataset_analysis/analyse_pubhealth.py


### Example output:
#Header keys: ['claim_id', 'claim', 'date_published', 'explanation', 'fact_checkers', 'main_text', 'sources', 'label', 'subjects']
#Total claims (train): 9832
#train.tsv
#PUBHEALTH labels: {'', 'unproven', 'false', 'mixture', 'snopes', 'true'}
#PUBHEALTH Dataset Statistics:
#Total Claims: 9832
#Supported Claims: 5078
#Refuted Claims: 3001
#Not Enough Info Claims: 291
#Conflicting Claims: 1434


#Header keys: ['claim_id', 'claim', 'date_published', 'explanation', 'fact_checkers', 'main_text', 'sources', 'label', 'subjects']
#Total claims: 1214
#dev.tsv
#PUBHEALTH labels: {'unproven', 'false', 'mixture', 'true'}
#PUBHEALTH Dataset Statistics:
#Total Claims: 1214
#Supported Claims: 629
#Refuted Claims: 380
#Not Enough Info Claims: 41
#Conflicting Claims: 164

#Header keys: ['', 'claim_id', 'claim', 'date_published', 'explanation', 'fact_checkers', 'main_text', 'sources', 'label', 'subjects']
#Total claims: 1235
# test.tsv
# PUBHEALTH labels: {'', 'false', 'mixture', 'unproven', 'true'}
# PUBHEALTH Dataset Statistics:
# Total Claims: 1235
# Supported Claims: 599
# Refuted Claims: 388
# Not Enough Info Claims: 45
# Conflicting Claims: 201

# Total claims across all files: 12281

# Total claims across all files: 5783
