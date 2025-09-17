"""Wikipedia Passages Dataset Creator

This script allows to extract text from the wikipedia dump and to process it into title-text dataset.
It receives paths to index of the wikipedia dump and the wikipedia dump itself and creates several "wiki_passages_d.csv" file, where d -- a numeric order of the file.
These files containg the DataFrame in a form of sentences extracted from the wikipedia article and corresponding to the titles of these articles.

Assumes the presence of wikipedia file from here: https://raw.githubusercontent.com/huggingface/datasets/master/datasets/wikipedia/wikipedia.py

Run: 
curl https://raw.githubusercontent.com/huggingface/datasets/master/datasets/wikipedia/wikipedia.py > wikipedia.py
"""

import argparse
import bz2
from bs4 import BeautifulSoup
import mwparserfromhell
import pandas as pd
import os
import nltk
import json
from functools import partial

from multiprocessing import Pool

from wikipedia import _parse_and_clean_wikicode


def parse_args():
    parser = argparse.ArgumentParser(description='Run extraction of wikipedia sentences')
    parser.add_argument('--index-path', type=str,
                        default="ruwiki-index.txt",
                        help='path to index to process wikipedia dump')
    parser.add_argument('--dump-path', type=str,
                        default="ruwiki-20220301-pages-articles-multistream.xml.bz2",
                        help='path to wikipedia dump')
    parser.add_argument('--output-path', type=str,
                        default="../lyon-data/",
                        help='path to output wikipedia passages dataset')
    parser.add_argument('--to-ignore-path', type=str,
                        default="sections_to_ignore.json",
                        help='path to a json file with information what sections to ignore')
    parser.add_argument('--language', type=str,
                        default="russian",
                        help='language for sentence segmentation')
    parser.add_argument('--limit-per-file', type=int,
                        default=10000000,
                        help='a limit of output records with title-text information per file')

    args = parser.parse_args()
    return args


def split_examples(examples, tokenizer):
    """Splits the title-text examples into sentences, using the given tokenizer
    
    Parameters:
    examples -- a dictionary of titles and texts corresponding to them, extracted from wikipedia articles
    tokenizer -- a tokenizer to use to split texts into sentences
    
    Returns:
    A dictionary of titles and texts, where each record is a sentence from the wikipedia article 
    and a title corresponding to it.
    """
    splits = []
    titles = []
    for title, text in zip(examples["title"], examples["text"]):
        tokenized_text = tokenizer(text)
        splits.extend(tokenized_text)
        titles.extend([title] * len(tokenized_text))
    return {"title": titles, "text": splits}


def get_examples_update(pages, tokenizer, to_ignore_set, language_code):
    """Extracts title-text data from pages given.
    
    Parameters:
    pages -- pages of wikipedia articles extracted with BeautifulSoup
    tokenizer -- a tokenizer to use to split texts into sentences
    to_ignore_set -- a set of section names to ignore (links, references, etc)
    language_code -- a code of a language of wiki to parse text from
    
    Returns:
    A dictionary of titles and texts, where each record is a sentence from the wikipedia article 
    and a title corresponding to it.
    """
    page_titles = [p.find("title").text for p in pages]

    page_texts = [p.find("text").text for p in pages]
    
    processed_texts = []
    
    for text in page_texts:
        parsed = mwparserfromhell.parse(text)
        sections = parsed.get_sections()
        current_text = ""
        for section in sections:
            headings = section.filter_headings()
            if (len(headings) > 0) and (str(headings[0]).replace("=", " ").strip() in to_ignore_set):
                continue
            for heading in headings:
                section.remove(heading)
            current_text += " " + str(section)
        current_text = _parse_and_clean_wikicode(current_text, mwparserfromhell, language_code)
        current_text = " ".join(current_text.strip().split())
        processed_texts.append(current_text)

    examples = split_examples({'title': page_titles, 
                               'text': processed_texts},
                              tokenizer=tokenizer)

    return examples

    
def iterate_over_data(start_bytes, f):
    """Iterates over wikipdeia dump data
    
    Parameters:
    start_bytes -- index information about the wikipedia dump, byte positions of new pages starting
    f -- a compressed dump file to read
    
    Returns:
    Iterator over chunks containing pages information
    """
    for i in range(len(start_bytes) - 1):
        f.seek(start_bytes[i])
        readback = f.read(start_bytes[i + 1] - start_bytes[i] - 1)
        yield readback
        

def get_examples_from_readback(readback, tokenizer, to_ignore_set, language_code):
    """Gets title-text dictionary from a given chunk of data
    
    Parameters:
    readback -- a chunk of data having a compressed information about the wikipedia pages
    tokenizer -- a tokenizer to split texts into sentences
    to_ignore_set -- a set of section names to ignore (links, references, etc)
    language_code -- a code of a language of wiki to parse text from
    
    Returns:
    A dictionary of titles and texts, where each record is a sentence from the wikipedia article 
    and a title corresponding to it.
    """
    decomp = bz2.BZ2Decompressor()
    page_xml = decomp.decompress(readback).decode()
    soup = BeautifulSoup(page_xml, "lxml")
    pages_xml = soup.find_all("page")
    
    return get_examples_update(pages_xml, tokenizer=tokenizer, 
                               to_ignore_set=to_ignore_set, language_code=language_code)



if __name__ == "__main__":
    
    args = parse_args()
    
    with open(args.index_path, "r") as f:
        index_file = f.readlines()
        start_bytes = [int(x.split(":")[0]) for x in index_file]

    start_bytes = set(start_bytes)
    start_bytes = list(start_bytes)
    start_bytes.sort()


    DUMP_FILE = args.dump_path

    file_size = os.path.getsize(DUMP_FILE)
    start_bytes.append(file_size + 1)
    
    language_code = None
    
    if args.language == "russian":
        tokenizer = partial(nltk.sent_tokenize, language="russian")
        language_code = "ru"
    elif args.language == "polish":
        tokenizer = partial(nltk.sent_tokenize, language="polish")
        language_code = "pl"
    else:
        print(f"The special tokenizer for {args.language} is not supported yet, using the default nltk tokenizer")
        tokenizer = nltk.sent_tokenize
        if args.language == "breton":
            language_code = "br"
        
    to_ignore_set = set()
    
    if language_code != None:
        with open(args.to_ignore_path, 'r') as f:
            to_ignore_dic = json.load(f)
        
        if language_code in to_ignore_dic:
            to_ignore_set = set(to_ignore_dic[language_code])


    passages_dic = {'title':[],'text':[]}
    cnt = 0
    with open(DUMP_FILE, 'rb') as f:
        with Pool(20) as p:
            func = partial(get_examples_from_readback, 
                           tokenizer=tokenizer, 
                           to_ignore_set=to_ignore_set,
                           language_code=language_code)
            for example_update in p.imap(func, 
                                         iterate_over_data(start_bytes, f)):
                passages_dic['title'].extend(example_update['title'])
                passages_dic['text'].extend(example_update['text'])

                if len(passages_dic['title']) > args.limit_per_file:
                    passages_df = pd.DataFrame(passages_dic)
                    passages_df.to_csv(f"{args.output_path}wiki_passages_{cnt}.csv", index=False)
                    passages_dic = {'title':[],'text':[]}
                    print("New output file:", cnt)
                    cnt += 1


    if len(passages_dic['title']) > 0:
        passages_df = pd.DataFrame(passages_dic)
        passages_df.to_csv(f"{args.output_path}wiki_passages_{cnt}.csv", index=False)

    print("Done")
