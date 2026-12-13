// CS 4265 - Assignment 3: Decision Tree Classification
// Run from Spark Shell with: :load decision_tree.scala

import org.apache.spark.ml.classification.DecisionTreeClassifier
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.sql.functions._

// PART 1: Load and explore the CSV dataset.
// Change this path if Student.csv is in another folder.
val csvPath = "Student.csv"
val rawStudents = spark.read.option("header", "true").option("inferSchema", "true").option("encoding", "UTF-8").csv(csvPath)
// Remove a possible UTF-8 BOM from the first column header.
val students = rawStudents.toDF(rawStudents.columns.map(_.replace("\uFEFF", "")): _*)
println("\n========== PART 1: DATA EXPLORATION ==========")
println("First 10 rows:")
students.show(10, false)
println("Schema:")
students.printSchema()
println("Selected column data types:")
Seq("Study_Hours", "Attendance", "Previous_GPA", "Pass").foreach(c => println(s"$c: ${students.schema(c).dataType}"))
println(s"Total students: ${students.count()}")

// PART 2: Select predictors without ID, target leakage, or final outcome GPA.
val featureColumns = Array("Study_Hours", "Attendance", "Assignments_Completed", "Previous_GPA", "Sleep_Hours", "Screen_Time")
val assembler = new VectorAssembler().setInputCols(featureColumns).setOutputCol("features")
val prepared = assembler.transform(students).withColumn("label", col("Pass").cast("double"))
println("\n========== PART 2: PREPARED DATA ==========")
prepared.select("Student_ID", "features", "label").show(50, false)

// PART 3: Create, fit, and display the decision tree.
val classifier = new DecisionTreeClassifier().setLabelCol("label").setFeaturesCol("features").setSeed(42L)
val model = classifier.fit(prepared)
println("\n========== PART 3: DECISION TREE ==========")
println(model.toDebugString)

// PART 4: Predict each student's class and compare it with the actual label.
// The rubric asks for predictions on the prepared dataset (training data).
val predictions = model.transform(prepared)
println("\n========== PART 4: PREDICTIONS ==========")
predictions.select("Student_ID", "label", "prediction").orderBy("Student_ID").show(50, false)
val correct = predictions.filter(col("label") === col("prediction")).count()
val incorrect = predictions.filter(col("label") =!= col("prediction")).count()
println(s"Correct predictions: $correct")
println(s"Incorrect predictions: $incorrect")

// PART 5: Accuracy, confusion matrix, and feature importance.
val evaluator = new MulticlassClassificationEvaluator().setLabelCol("label").setPredictionCol("prediction").setMetricName("accuracy")
val accuracy = evaluator.evaluate(predictions)
println("\n========== PART 5: MODEL EVALUATION ==========")
println(f"Accuracy (decimal): $accuracy%.4f")
println(f"Accuracy (percentage): ${accuracy * 100}%.2f%%")
println("Confusion matrix (actual label vs. predicted label):")
predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").show(false)
println("Feature importance (same order as VectorAssembler):")
featureColumns.zipWithIndex.foreach { case (name, index) =>
  println(f"$name%-24s ${model.featureImportances(index)}%.6f")
}
println("Interpretation: Larger importance values indicate greater contribution to the tree's splits; zero means the feature was not used.")
println("Note: Accuracy above is evaluated on training data, not an independent test set.")
