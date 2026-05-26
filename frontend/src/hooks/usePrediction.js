import { useState, useCallback } from 'react';
import { predictNews } from '../services/api';

/**
 * Custom hook that encapsulates the prediction request lifecycle.
 * Returns { result, isLoading, error, analyze }.
 */
export function usePrediction() {
  const [result, setResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const analyze = useCallback(async (text, modelVersion = 'v1') => {
    setIsLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await predictNews(text, modelVersion);
      setResult(data);
    } catch (err) {
      setError(err?.response?.data?.detail || 'An unexpected error occurred. Please try again.');
    } finally {
      setIsLoading(false);
    }
  }, []);

  return { result, isLoading, error, analyze };
}
