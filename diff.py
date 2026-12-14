import difflib as dl
import pandas as pd
from utils import load_statement, split_sentences, get_statement_dates, DATA_DIR

PAIR_THRESHOLD = 0.3
CONFIDENT_THRESHOLD = 0.5

def pair_sentences(old_sentences, new_sentences):
    pairs = []
    replace_pairs = []
    used_old_index = set()
    used_new_index = set()
    for i in range(len(old_sentences)):
        for j in range(len(new_sentences)):
            pairs.append((similarity(old_sentences[i], new_sentences[j]), i, j))
    pairs = sorted(pairs, key=lambda x:x[0], reverse=True)
    for score, old_index, new_index in pairs:
        if old_index in used_old_index:
            continue
        if new_index in used_new_index:
            continue
        if score >= PAIR_THRESHOLD:
            replace_pairs.append((old_index, new_index, score))
            used_old_index.add(old_index)
            used_new_index.add(new_index)
    deletions = [i for i in range(len(old_sentences)) if i not in used_old_index]
    insertions = [j for j in range(len(new_sentences)) if j not in used_new_index]
    replace_pairs = sorted(replace_pairs, key=lambda x:x[0])
    return replace_pairs, deletions, insertions

def similarity(text1, text2):
    words1 = text1.split()
    words2 = text2.split()
    matcher = dl.SequenceMatcher(None, words1, words2)
    similarity_score = matcher.ratio()
    return similarity_score

def change_score(text1, text2):
    similarity_score = similarity(text1, text2)
    return (1-similarity_score)
    
def word_diff(text1, text2):
    words1 = text1.split()
    words2 = text2.split()
    matcher = dl.SequenceMatcher(None, words1, words2)
    word_diff_list = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        chunk1 = " ".join(words1[i1:i2])
        chunk2 = " ".join(words2[j1:j2])
        word_diff_list.append((tag, chunk1, chunk2))
    return word_diff_list

def print_word_diff(word_diff_list):
    for tag, chunk1, chunk2 in word_diff_list:
        if tag == "equal":
            print(f"Unchanged: {chunk1}")
        elif tag == "replace":
            print(f"Replaced:  '{chunk1}' -> '{chunk2}'")
        elif tag == "delete":
            print(f"Deleted:   '{chunk1}'")
        elif tag == "insert":
            print(f"Inserted:  '{chunk2}'")

def redline(date1, date2):
    statement1 = load_statement(date1)
    statement2 = load_statement(date2)
    sentences1 = split_sentences(statement1)
    sentences2 = split_sentences(statement2)
    matcher = dl.SequenceMatcher(None, sentences1, sentences2)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            print(f"[{i2-i1} {"sentence" if i2-i1 == 1 else "sentences"} unchanged]")
        elif tag == "delete":
            print("Deleted:")
            for sentence in sentences1[i1:i2]:
                print(sentence)
        elif tag == "insert":
            print("Inserted:")
            for sentence in sentences2[j1:j2]:
                print(sentence)
        elif tag == "replace":
            replace_pairs, deletions, insertions = pair_sentences(sentences1[i1:i2], sentences2[j1:j2])
            for old_index, new_index, score in replace_pairs:
                if score >= CONFIDENT_THRESHOLD:
                    print(f"[Edited sentence, score:{score:.2f}]")
                else:
                    print(f"[Possible rewrite, score:{score:.2f}]")
                print_word_diff(word_diff(sentences1[i1+old_index],sentences2[j1+new_index]))
            for i in deletions:
                print(f"Deleted: {sentences1[i1+i]}")
            for j in insertions:
                print(f"Inserted: {sentences2[j1+j]}")

def build_change_table():
    dates = get_statement_dates()
    change_data = []
    for i in range(len(dates) - 1):
        date1 = (dates[i])
        date2 = (dates[i+1])
        text1 = load_statement(date1)
        text2 = load_statement(date2)
        change_data.append({"date": date2,"prev_date": date1,"frac_changed": round(change_score(text1, text2),4)})
    changes_df = pd.DataFrame(change_data)
    changes_df.to_csv(DATA_DIR / "change.csv", index=False)

if __name__ == "__main__":
    build_change_table()
