using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using Microsoft.ML;
using Microsoft.ML.Data;
using OxyPlot;
using OxyPlot.Series;
using OxyPlot.SkiaSharp;

namespace MLNetRegressionDemo
{
    // Define input data class
    public class HousingData
    {
        [LoadColumn(0)]
        public float Size { get; set; }

        [LoadColumn(1), ColumnName("Label")]
        public float Price { get; set; }
    }

    // Define output prediction class
    public class HousingPrediction
    {
        [ColumnName("Score")]
        public float Price { get; set; }
    }

    class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("🏗️  Starting ML.NET Linear Regression Demo...\n");

            // Create MLContext
            var mlContext = new MLContext(seed: 1);

            // Step 1️⃣: Create in-memory dataset
            var samples = new List<HousingData>
            {
                new HousingData { Size = 1.1f, Price = 1.2f },
                new HousingData { Size = 1.9f, Price = 2.3f },
                new HousingData { Size = 2.8f, Price = 3.0f },
                new HousingData { Size = 3.4f, Price = 3.2f },
                new HousingData { Size = 4.5f, Price = 4.0f },
                new HousingData { Size = 5.0f, Price = 4.5f },
                new HousingData { Size = 6.0f, Price = 5.0f },
                new HousingData { Size = 7.0f, Price = 6.0f }
            };

            // Step 2️⃣: Load data
            var data = mlContext.Data.LoadFromEnumerable(samples);

            // Step 3️⃣: Split data (train/test)
            var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.25);
            var trainData = split.TrainSet;
            var testData = split.TestSet;

            // Step 4️⃣: Define pipeline
            var pipeline = mlContext.Transforms.Concatenate("Features", nameof(HousingData.Size))
                .Append(mlContext.Regression.Trainers.Sdca(labelColumnName: "Label", maximumNumberOfIterations: 100));

            // Step 5️⃣: Train the model
            Console.WriteLine("🚀 Training the model...");
            var model = pipeline.Fit(trainData);

            // Step 6️⃣: Evaluate
            Console.WriteLine("📊 Evaluating the model...");
            var predictions = model.Transform(testData);
            var metrics = mlContext.Regression.Evaluate(predictions, labelColumnName: "Label", scoreColumnName: "Score");

            Console.WriteLine($"\n🔹 Evaluation Metrics:");
            Console.WriteLine($"   R² Score: {metrics.RSquared:0.###}");
            Console.WriteLine($"   MAE:      {metrics.MeanAbsoluteError:0.###}");
            Console.WriteLine($"   MSE:      {metrics.MeanSquaredError:0.###}");
            Console.WriteLine($"   RMSE:     {metrics.RootMeanSquaredError:0.###}\n");

            // Step 7️⃣: Make predictions
            var predEngine = mlContext.Model.CreatePredictionEngine<HousingData, HousingPrediction>(model);
            var testSample = new HousingData { Size = 5.5f };
            var prediction = predEngine.Predict(testSample);

            Console.WriteLine($"🏡 Predicted price for size={testSample.Size} => {prediction.Price:0.00}\n");

            // Step 8️⃣: Visualize Actual vs Predicted
            Console.WriteLine("🖼️  Generating plot...");

            // Get all predictions for plotting
            var predictionData = mlContext.Data.CreateEnumerable<HousingData>(testData, reuseRowObject: false).ToList();
            var predictedValues = predictionData.Select(p => new HousingPrediction
            {
                Price = predEngine.Predict(p).Price
            }).ToList();

            var plotModel = new PlotModel { Title = "Actual vs Predicted Prices", Background = OxyColors.White };

            var actualSeries = new ScatterSeries { Title = "Actual", MarkerType = MarkerType.Circle };
            var predictedSeries = new ScatterSeries { Title = "Predicted", MarkerType = MarkerType.Cross };

            for (int i = 0; i < predictionData.Count; i++)
            {
                actualSeries.Points.Add(new ScatterPoint(predictionData[i].Size, predictionData[i].Price));
                predictedSeries.Points.Add(new ScatterPoint(predictionData[i].Size, predictedValues[i].Price));
            }

            plotModel.Series.Add(actualSeries);
            plotModel.Series.Add(predictedSeries);

            // Export plot
            var outputPath = Path.Combine(Directory.GetCurrentDirectory(), "actual_vs_predicted.png");
            OxyPlot.SkiaSharp.PngExporter.Export(plotModel, outputPath, 600, 400, 96);

            Console.WriteLine($"✅ Plot saved at: {outputPath}\n");

            // Step 9️⃣: Save the trained model
            var modelPath = Path.Combine(Directory.GetCurrentDirectory(), "MLModel.zip");
            mlContext.Model.Save(model, trainData.Schema, modelPath);
            Console.WriteLine($"💾 Model saved to: {modelPath}");
        }
    }
}
