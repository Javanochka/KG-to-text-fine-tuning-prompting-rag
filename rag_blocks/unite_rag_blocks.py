import glob
import argparse
import tqdm
import pandas as pd
from scipy.stats import norm
from random import random
import datetime

def parse_args():
    #arguments for model and data paths
    
    parser = argparse.ArgumentParser(description='Given a folder with blocks in csv files outputs new blocks according to the needed size')
    parser.add_argument('--input-path', type=str,
                        help='path to the folder with csv')
    parser.add_argument('--output-path', type=str,
                        help='path to the output folder')
    parser.add_argument('--output-pref', type=str,
                        help='prefix of the output files')
                        
    #parser.add_argument('--min-char', type=int, help='minimum number of characters per block')
    #parser.add_argument('--max-char', type=int, help='maximum number of characters per block')
    parser.add_argument('--mean-char', type=int)
    parser.add_argument('--std-char', type = int)
    args = parser.parse_args()
    return args
    
    
def is_good(self, text):
    s_text = text.lower()
    if "#redirect" in s_text:
        return False
    if "#перенаправление" in s_text:
        return False
    return True 
    
if __name__ == '__main__':
    args = parse_args()
    
    files = sorted(glob.glob(args.input_path + "/*.csv"))
    
    loc = args.mean_char
    scale = args.std_char/2.5
    
    for i, filename in enumerate(files):
        print("Processing csv number", i)
        df = pd.read_csv(filename)
        
        # filter df
        mask = ~(df['text'].str.contains("#redirect", case=False) | df['text'].str.contains('#перенаправление', case=False))
        print("Before filtering", len(df))
        df = df[mask]
        print("After filtering", len(df))
        # group by title
        new_dic = {'title':[], 'text':[]}
        grouped = df.groupby(by='title')
        # regroup sentences
        for title, c_df in grouped:
            sents = c_df['text'].values
            cur_sent = sents[0]
            cur_id = 1
            while cur_id < len(sents):
                len1 = len(cur_sent)
                len2 = len(cur_sent) + 1 + len(sents[cur_id])
                p1 = random() * norm.pdf(len1, loc=loc, scale=scale)
                p2 = random() * norm.pdf(len2, loc=loc, scale=scale)
                #print(p1, p2)
                if p1 < 1e-8:
                    cur_sent = sents[cur_id]
                    cur_id += 1
                elif p1 > p2:
                    new_dic['title'].append(title)
                    new_dic['text'].append(cur_sent)
                    cur_sent = sents[cur_id]
                    cur_id += 1
                else:
                    cur_sent += " " + sents[cur_id]
                    cur_id += 1
            new_dic['title'].append(title)
            new_dic['text'].append(cur_sent)
        # save it to output_path/output_prefix
        new_df = pd.DataFrame(new_dic)
        print("Result df size", len(new_df))
        new_df.to_csv(args.output_path + "/" + args.output_pref + f"_{i}.csv", index=False)
        print("Processed one more", datetime.datetime.now())
    
