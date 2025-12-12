using Microsoft.AspNetCore.Mvc;
using MLNetRegressionAPI.Services;

namespace MLNetRegressionAPI.Controllers
{
    [ApiController]
    [Route("api/[controller]")]
    public class IrisController : ControllerBase
    {
        private readonly IrisMLService _irisService;

        public IrisController(IrisMLService irisService)
        {
            _irisService = irisService;
        }

        /// <summary>
        /// Train the Iris classification model and save it.
        /// </summary>
        [HttpGet("train")]
        public IActionResult TrainModel()
        {
            try
            {
                var result = _irisService.Train();
                return Ok(new { message = result });
            }
            catch (Exception ex)
            {
                return BadRequest(new { error = ex.Message });
            }
        }

        /// <summary>
        /// Predicts the Iris species based on input flower dimensions.
        /// </summary>
        [HttpPost("predict")]
        public IActionResult Predict([FromBody] IrisInputModel input)
        {
            try
            {
                var result = _irisService.Predict(input.SepalLength, input.SepalWidth, input.PetalLength, input.PetalWidth);
                return Ok(new { predictedLabel = result });
            }
            catch (Exception ex)
            {
                return BadRequest(new { error = ex.Message });
            }
        }
    }

    /// <summary>
    /// DTO for prediction requests
    /// </summary>
    public class IrisInputModel
    {
        public float SepalLength { get; set; }
        public float SepalWidth { get; set; }
        public float PetalLength { get; set; }
        public float PetalWidth { get; set; }
    }
}
