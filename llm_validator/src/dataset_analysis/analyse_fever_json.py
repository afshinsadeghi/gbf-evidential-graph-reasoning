import json

def analyse_fever_json(file_path):


    """
    ARGs:
        file_path: Path to the FEVER JSON file
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    total_claims = len(data)
    supported_claims = sum(1 for item in data if item.get('label',None) == 'Supported')
    refuted_claims = sum(1 for item in data if item.get('label', None) == 'Refuted')
    not_enough_info_claims = sum(1 for item in data if item.get('label',None) == 'Not Enough Evidence')
    conflicting = sum(1 for item in data if item.get('label',None) == "Conflicting Evidence/Cherrypicking")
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
    sum_all  = 0
    for file_name in ['train.json', 'dev.json', 'test.json']:
        file_path = 'llm_validator/data/AVeriTeC_2024/short_samples/' + file_name # can be test and dev and train
        stats = analyse_fever_json(file_path)
        print(f"FEVER labels: {stats['labels']}")
        print("FEVER Dataset Statistics:")
        print(f"Total Claims: {stats['total_claims']}")
        print(f"Supported Claims: {stats['supported_claims']}")
        print(f"Refuted Claims: {stats['refuted_claims']}")
        print(f"Not Enough Info Claims: {stats['not_enough_info_claims']}")
        print(f"Conflicting Claims: {stats['conflicting']}")
        sum_all += stats['total_claims']
    print(f"Total claims across all files: {sum_all}")
if __name__ == "__main__":
    main()   


### Example output:
# train.json
# FEVER labels: {'Refuted', 'Conflicting Evidence/Cherrypicking', 'Supported', 'Not Enough Evidence'}
# FEVER Dataset Statistics:
# Total Claims: 3068
# Supported Claims: 849
# Refuted Claims: 1742
# Not Enough Info Claims: 282
# Conflicting Claims: 195

# test.json
# FEVER labels: {None}
# FEVER Dataset Statistics:
# Total Claims: 2215
# Supported Claims: 0
# Refuted Claims: 0
# Not Enough Info Claims: 0
# Conflicting Claims: 0

# FEVER labels: {'Refuted', 'Supported', 'Not Enough Evidence', 'Conflicting Evidence/Cherrypicking'}
# FEVER Dataset Statistics:
# Total Claims: 500
# Supported Claims: 122
# Refuted Claims: 305
# Not Enough Info Claims: 35
# Conflicting Claims: 38

# Total claims across all files: 5783