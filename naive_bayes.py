{
  "metadata": {
    "kernelspec": {
      "name": "xpython",
      "display_name": "Python 3.13 (XPython)",
      "language": "python"
    },
    "language_info": {
      "codemirror_mode": {
        "name": "ipython",
        "version": 3
      },
      "file_extension": ".py",
      "mimetype": "text/x-python",
      "name": "python",
      "nbconvert_exporter": "python",
      "pygments_lexer": "ipython3",
      "version": "3.13.1"
    }
  },
  "nbformat_minor": 5,
  "nbformat": 4,
  "cells": [
    {
      "id": "32315d56-1d6c-4da7-99bd-89cd5041c3dd",
      "cell_type": "code",
      "source": "# -----------------------------\n# Training Data\n# -----------------------------\ndata = [\n    ['Youth','High','No','Fair','No'],\n    ['Youth','High','No','Excellent','No'],\n    ['Middle','High','No','Fair','Yes'],\n    ['Senior','Medium','No','Fair','Yes'],\n    ['Senior','Low','Yes','Fair','Yes'],\n    ['Senior','Low','Yes','Excellent','No'],\n    ['Middle','Low','Yes','Excellent','Yes'],\n    ['Youth','Medium','No','Fair','No'],\n    ['Youth','Low','Yes','Fair','Yes'],\n    ['Senior','Medium','Yes','Fair','Yes'],\n    ['Youth','Medium','Yes','Excellent','Yes'],\n    ['Middle','Medium','No','Excellent','Yes'],\n    ['Middle','High','Yes','Fair','Yes'],\n    ['Senior','Medium','No','Excellent','No']\n]\n\n# -----------------------------\n# Test Sample\n# -----------------------------\ntest_sample = ['Youth', 'Medium', 'Yes', 'Fair']\n\n# -----------------------------\n# Count Yes and No\n# -----------------------------\nyes_total = 0\nno_total = 0\n\nfor row in data:\n    if row[-1] == 'Yes':\n        yes_total += 1\n    else:\n        no_total += 1\n\n# -----------------------------\n# Prior Probabilities\n# -----------------------------\np_yes = yes_total / len(data)\np_no = no_total / len(data)\n\n# -----------------------------\n# Calculate Likelihoods\n# -----------------------------\nfor i in range(len(test_sample)):\n\n    feature_value = test_sample[i]\n\n    yes_match = 0\n    no_match = 0\n\n    unique_values = []\n\n    for row in data:\n\n        if row[i] not in unique_values:\n            unique_values.append(row[i])\n\n        if row[i] == feature_value:\n            if row[-1] == 'Yes':\n                yes_match += 1\n            else:\n                no_match += 1\n\n    # Number of unique values of the attribute\n    vocab_size = len(unique_values)\n\n    # Laplace Smoothing\n    p_yes *= (yes_match + 1) / (yes_total + vocab_size)\n    p_no *= (no_match + 1) / (no_total + vocab_size)\n\n# -----------------------------\n# Prediction\n# -----------------------------\nif p_yes > p_no:\n    prediction = \"Yes\"\nelse:\n    prediction = \"No\"\n\n# -----------------------------\n# Output\n# -----------------------------\nprint(\"Probability of Yes =\", round(p_yes, 6))\nprint(\"Probability of No  =\", round(p_no, 6))\nprint(\"Prediction =\", prediction)",
      "metadata": {
        "trusted": true
      },
      "outputs": [],
      "execution_count": null
    }
  ]
}