using Microsoft.ML;
using MLNetRegressionAPI.Models;

namespace MLNetRegressionAPI.Services
{
    public class PredictionService
    {
        private readonly MLContext _mlContext;
        private readonly PredictionEngine<HousingData, HousingPrediction> _predictionEngine;

        public PredictionService()
        {
            _mlContext = new MLContext();
            //string modelPath = Path.Combine(Directory.GetCurrentDirectory(), "MLModel.zip");
            ITransformer model = _mlContext.Model.Load("D:\\ai_ml_net\\MLNet\\MLNetRegressionDemo\\model.zip", out var inputSchema);
            _predictionEngine = _mlContext.Model.CreatePredictionEngine<HousingData, HousingPrediction>(model);
        }

        public float Predict(float size)
        {
            var input = new HousingData { Size = size };
            var prediction = _predictionEngine.Predict(input);
            return prediction.Price;
        }
    }
}
