import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '/api/v1',
  headers: { 'Content-Type': 'application/json' },
  timeout: 30000,
});

/**
 * POST /predict
 * @param {string} text - News headline or article text.
 * @returns {Promise<{prediction: string, confidence: number}>}
 */
export const predictNews = async (text, modelVersion = 'v1') => {
  const response = await api.post('/predict', { text, model_version: modelVersion });
  return response.data;
};

/**
 * POST /feedback
 * @param {string} predictionId - UUID of the prediction to correct.
 * @param {string} userCorrection - "Fake" or "True".
 * @param {string|null} comments - Optional comment.
 */
export const submitFeedback = async (predictionId, userCorrection, comments = null) => {
  const response = await api.post('/feedback', {
    prediction_id: predictionId,
    user_correction: userCorrection,
    comments,
  });
  return response.data;
};

/**
 * GET /stats
 * @returns {Promise<{total_predictions, fake_count, true_count, fake_ratio, true_ratio}>}
 */
export const fetchStats = async () => {
  const response = await api.get('/stats');
  return response.data;
};

export default api;
