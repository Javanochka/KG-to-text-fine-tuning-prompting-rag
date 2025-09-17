import pandas as pd
import argparse
import json

def parse_args():
    parser = argparse.ArgumentParser(description='Process json input files into interno format')
    parser.add_argument('--i-json') # json to process
    parser.add_argument('--o-json') # output json
    return parser.parse_args()
    
if __name__ == '__main__':
    args = parse_args()
    
    with open(args.i_json, 'r') as f:
        i_data = json.load(f)
    
    id = 1
    
    o_data_entries = []
    
    for entry in i_data['entries']:
        new_entry = {}
        new_entry['category'] = entry['category']
        new_entry['dbpedialinks'] = []
        new_entry['lexicalisations'] = []
        for lex_id, lex in enumerate(entry['lexicalisations']['ru']):
            new_entry['lexicalisations'].append({'comment': 'good', 
                                                 'lang': 'ru', 
                                                 'lex': lex['lex'], 
                                                 'xml_id': f"Id{lex_id + 1}"})
        links = []
        for key, value in entry['labels']['ru'].items():
            links.append({'subject': key, 'property': 'sameAs', 'object': value})
        new_entry['links'] = links
        tripleset = []
        for triple in entry['modifiedtripleset']:
            new_triple = {}
            new_triple['subject'] = triple['subject'].replace(' ', '_')
            new_triple['property'] = ''.join([x if i == 0 else x[0].title() + x[1:] for i, x in enumerate(triple['property'].split())])
            new_triple['object'] = triple['object'].replace(' ', '_')
            tripleset.append(new_triple)
        new_entry['originaltriplesets'] = {'originaltripleset': tripleset}
        new_entry['modifiedtripleset'] = tripleset
        new_entry['shape'] = ""
        new_entry['shape_type'] = ""
        new_entry['size'] = str(len(tripleset))
        new_entry['xml_id'] = f"Id{str(id)}"
        o_data_entries.append({str(id): new_entry})
        id += 1
        
            
    
    with open(args.o_json, 'w') as f:
        json.dump({'entries': o_data_entries}, f, indent=4, ensure_ascii=False)
            
