# Student Performance Classification

**Scala · Apache Spark MLlib · Decision trees**

Can six measures of study habits and prior performance separate passing and failing outcomes in a small classroom dataset? This project fits a binary decision tree to 50 course examples and examines the rules the model learned.

[Scala source](decision_tree.scala) · [Course dataset](Student.csv) · [Model output](results.txt)

## What the tree learned

A single split at `Study_Hours = 9.5` separated all 50 training examples. The tree predicted fail at or below 9.5 hours and pass above it.

| Recorded outcome | Predicted fail | Predicted pass |
| --- | ---: | ---: |
| Fail | 14 | 0 |
| Pass | 0 | 36 |

**Training accuracy was 100% (50/50).** The script fits and evaluates the tree on the same rows. Performance on new data remains unknown. The split gave all feature importance to study hours. The other five features received zero because the tree needed no further splits. This pattern describes this dataset and gives no evidence for a universal study-time threshold.

## How the model works

1. Read the CSV into a Spark DataFrame, inspect the schema, and check the row count.
2. Assemble six numeric inputs with `VectorAssembler` in the order below.
3. Train a `DecisionTreeClassifier` with seed 42 using `Pass` as the label (1 = pass, 0 = fail).
4. Compare the predicted and recorded labels, count errors, and inspect feature importance.

| Index | Input |
| --- | --- |
| 0 | Study_Hours |
| 1 | Attendance |
| 2 | Assignments_Completed |
| 3 | Previous_GPA |
| 4 | Sleep_Hours |
| 5 | Screen_Time |

`Student_ID` identifies rows. `Final_GPA` is an end-of-course outcome that could leak information about the label. Both stay outside the feature vector.

## Run locally

Tested with Apache Spark 4.2.0, Scala 2.13.18 and JDK 21. From this directory, start Spark Shell with the CSV beside the script.

```bash
spark-shell --master 'local[2]'
```

At the Scala prompt, run the following command.

```scala
:load decision_tree.scala
```

The shell prints the schema, feature vectors, tree rules, predictions, confusion counts and feature importance.
