using Microsoft.ML.Data;

namespace MLNetRegressionAPI.Models
{
    public class HousingData
    {
        [LoadColumn(0)]
        public float Size { get; set; }

        [LoadColumn(1)]
        public float Price { get; set; }
    }

    public class HousingPrediction
    {
        [ColumnName("Score")]
        public float Price { get; set; }
    }
}
