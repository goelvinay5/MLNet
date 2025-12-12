using Microsoft.AspNetCore.Mvc;
using MLNetRegressionAPI.Services;

namespace MLNetRegressionAPI.Controllers
{
    [ApiController]
    [Route("api/[controller]")]
    public class AdvancedRegressionController : ControllerBase
    {
        private readonly AdvancedRegressionMLService _mlService;

        public AdvancedRegressionController(AdvancedRegressionMLService mlService)
        {
            _mlService = mlService;
        }

        [HttpGet("train")]
        public IActionResult TrainModel()
        {
            try
            {
                var result = _mlService.Train();
                return Ok(result);
            }
            catch (Exception ex)
            {
                return BadRequest(ex.Message);
            }
        }

        [HttpPost("predict")]
        public IActionResult Predict([FromBody] ModelInput input)
        {
            try
            {
                var prediction = _mlService.Predict(input);
                return Ok(new { PredictedPrice = prediction });
            }
            catch (Exception ex)
            {
                return BadRequest(ex.Message);
            }
        }
    }
}
