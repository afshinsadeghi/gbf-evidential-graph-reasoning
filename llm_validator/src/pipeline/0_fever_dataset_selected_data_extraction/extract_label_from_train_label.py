import json
import csv
train_label_file = "../../../data/train_with_label.json"

def extract_label_from_train_label(train_label_file, relabel = False):
    with open(train_label_file, 'r') as f:
        data = json.load(f)
    
    label_list = []
    id_list = []
    id = -1
    for item in data:
        id = id + 1
        label = item.get('label', None)
        if relabel:
            if label == "Supported":
                label = "CONFIRMED"
            elif label == "Refuted":
                label = "REJECTED"
            else :
                label = "INSUFFICIENT_EVIDENCE"
        if label is not None:
            label_list.append(label)
        else:
            label_list.append("") # if there is no label, we append an empty string to keep the same length of the list as the data
        id_list.append(str(id)) # we append the id to keep the same length of the list as the data, and to have a unique identifier for each item in the data
    claim_list = []
    for item in data:
        claim = item.get('claim', None)
        if claim is not None:
            claim = claim.replace("\n", " ").replace("\t", " ") # we replace new line and tab characters with space to avoid issues when writing to csv file
            claim_list.append(claim)
        else:
            claim_list.append("") # if there is no claim, we append an empty string to keep the same length of the list as the data
    
    
    return id_list,label_list,claim_list


id_list,label_list,claim_list = extract_label_from_train_label(train_label_file, relabel=False)

csv.register_dialect('custom_csv', delimiter='\t', quoting=csv.QUOTE_NONE, escapechar='\\')
with open('train_label_original_labels.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile, dialect='custom_csv')
    writer.writerow(['id', 'label', 'claim'])
    for id_, label, claim in zip(id_list, label_list, claim_list):
        writer.writerow([id_, label, claim])

id_list,label_list,claim_list = extract_label_from_train_label(train_label_file, relabel=True)
with open('train_claim_label.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile, dialect='custom_csv')
    writer.writerow(['id', 'label', 'claim'])
    for id_, label, claim in zip(id_list, label_list, claim_list):
        writer.writerow([id_, label, claim])


# how to read and make a dictionary from the csv file, with id as key and label and claim as values in a dictionary
claim_dic = {}
label_dic = {}

print("Reading into a dictionary from the csv file, with id as key and label and claim as values in a dictionary")
with open('train_claim_label.csv', 'r') as csvfile:    
       csvFile = csv.reader(csvfile, delimiter='\t')#.__next__() # skip header
       for row in csvFile:
            print("row: ", row)
            id_, label, claim = row
            claim_dic[id_] = claim
            label_dic[id_] = label

print("Last id_: ", id_)
print("claim_dic[460]: ", claim_dic["460"])
print("label_dic[460]: ", label_dic["460"])

print("claim_dic[461]: ", claim_dic["461"])
print("label_dic[461]: ", label_dic["461"])