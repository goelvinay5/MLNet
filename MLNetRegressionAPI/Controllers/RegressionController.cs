using Microsoft.AspNetCore.Mvc;
using MLNetRegressionAPI.Services;

namespace MLNetRegressionAPI.Controllers
{
    [ApiController]
    [Route("api/[controller]")]
    public class RegressionController : ControllerBase
    {
        private readonly RegressionMLService _service;

        public RegressionController(RegressionMLService service)
        {
            _service = service;
        }

        [HttpGet("train")]
        public IActionResult TrainModel()
        {
            var result = _service.Train();
            return Ok(new { message = result });
        }

        [HttpGet("predict")]
        public IActionResult Predict([FromQuery] float size, [FromQuery] float rooms)
        {
            var price = _service.Predict(size, rooms);
            return Ok(new { predictedPrice = price });
        }
    }
}
