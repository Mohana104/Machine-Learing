import csv
import math
import random
import time
from collections import Counter
random.seed(42)
# -----------------------------
# Load Dataset
# -----------------------------
def load_dataset(filename):
    with open(filename, "r") as file:
        reader = csv.reader(file)
        data = list(reader)

    header = data[0]
    dataset = data[1:]
    return header, dataset


# -----------------------------
# Train-Test Split
# -----------------------------
def train_test_split(dataset, test_size=0.3):
    dataset = dataset.copy()
    random.shuffle(dataset)
    split = int(len(dataset) * (1 - test_size))
    return dataset[:split], dataset[split:]


# -----------------------------
# Entropy
# -----------------------------
def entropy(data):
    labels = [row[-1] for row in data]
    counts = Counter(labels)
    total = len(data)

    ent = 0
    for count in counts.values():
        p = count / total
        ent -= p * math.log2(p)

    return ent


# -----------------------------
# Information Gain (ID3)
# -----------------------------
def information_gain(data, feature):
    total_entropy = entropy(data)

    values = set(row[feature] for row in data)

    weighted_entropy = 0

    for value in values:
        subset = [row for row in data if row[feature] == value]
        weighted_entropy += (len(subset) / len(data)) * entropy(subset)

    return total_entropy - weighted_entropy


# -----------------------------
# Gain Ratio (C4.5)
# -----------------------------
def gain_ratio(data, feature):

    gain = information_gain(data, feature)

    values = set(row[feature] for row in data)

    split_info = 0

    for value in values:
        subset = [row for row in data if row[feature] == value]
        p = len(subset) / len(data)

        split_info -= p * math.log2(p)

    if split_info == 0:
        return 0

    return gain / split_info


# -----------------------------
# Gini Impurity
# -----------------------------
def gini(data):

    labels = [row[-1] for row in data]

    counts = Counter(labels)

    impurity = 1

    total = len(data)

    for count in counts.values():
        p = count / total
        impurity -= p ** 2

    return impurity


# -----------------------------
# Weighted Gini (CART)
# -----------------------------
def gini_gain(data, feature):

    values = set(row[feature] for row in data)

    weighted = 0

    for value in values:
        subset = [row for row in data if row[feature] == value]
        weighted += (len(subset) / len(data)) * gini(subset)

    return 1 - weighted


# -----------------------------
# Majority Class
# -----------------------------
def majority_class(data):
    labels = [row[-1] for row in data]
    return Counter(labels).most_common(1)[0][0]


# -----------------------------
# Build Decision Tree
# -----------------------------
def build_tree(data, features, method):

    labels = [row[-1] for row in data]

    # all same class
    if len(set(labels)) == 1:
        return labels[0]

    # no features left
    if len(features) == 0:
        return majority_class(data)

    scores = []

    for feature in features:

        if method == "ID3":
            score = information_gain(data, feature)

        elif method == "C45":
            score = gain_ratio(data, feature)

        else:
            score = gini_gain(data, feature)

        scores.append((score, feature))

    best_feature = max(scores, key=lambda x: x[0])[1]

    tree = {best_feature: {}}

    values = set(row[best_feature] for row in data)

    remaining = [f for f in features if f != best_feature]

    for value in values:

        subset = [row for row in data if row[best_feature] == value]

        if len(subset) == 0:
            tree[best_feature][value] = majority_class(data)

        else:
            tree[best_feature][value] = build_tree(
                subset,
                remaining,
                method
            )

    return tree


# -----------------------------
# Prediction
# -----------------------------
def predict(tree, row):

    if not isinstance(tree, dict):
        return tree

    feature = list(tree.keys())[0]

    value = row[feature]

    if value not in tree[feature]:
        return None

    return predict(tree[feature][value], row)


# -----------------------------
# Evaluation Metrics
# -----------------------------
def evaluate(test, tree):

    TP = TN = FP = FN = 0

    positive = "Yes"

    for row in test:

        actual = row[-1]

        prediction = predict(tree, row)

        if prediction == positive and actual == positive:
            TP += 1

        elif prediction != positive and actual != positive:
            TN += 1

        elif prediction == positive and actual != positive:
            FP += 1

        else:
            FN += 1

    accuracy = (TP + TN) / (TP + TN + FP + FN)

    precision = TP / (TP + FP) if (TP + FP) else 0

    recall = TP / (TP + FN) if (TP + FN) else 0

    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0

    return accuracy, precision, recall, f1


# -----------------------------
# Tree Depth
# -----------------------------
def depth(tree):

    if not isinstance(tree, dict):
        return 1

    root = list(tree.keys())[0]

    return 1 + max(depth(x) for x in tree[root].values())


# -----------------------------
# Leaf Nodes
# -----------------------------
def leaf_nodes(tree):

    if not isinstance(tree, dict):
        return 1

    root = list(tree.keys())[0]

    return sum(leaf_nodes(x) for x in tree[root].values())


# -----------------------------
# Main Program
# -----------------------------
header, dataset = load_dataset("play_tennis.csv")

train, test = train_test_split(dataset)

features = list(range(len(header) - 1))

for algorithm in ["ID3", "C45", "CART"]:

    start = time.time()

    tree = build_tree(train, features, algorithm)

    end = time.time()

    accuracy, precision, recall, f1 = evaluate(test, tree)

    print("\n==============================")
    print("Algorithm :", algorithm)
    print("==============================")

    print("Accuracy  :", round(accuracy, 3))
    print("Precision :", round(precision, 3))
    print("Recall    :", round(recall, 3))
    print("F1 Score  :", round(f1, 3))
    print("Depth     :", depth(tree))
    print("Leaves    :", leaf_nodes(tree))
    print("Train Time:", round(end - start, 6), "seconds")





