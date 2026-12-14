import {
  HealthResponse,
  MetadataResponse,
  PredictionRequest,
  PredictionResponse,
  PredictionHistoryItem,
  FeedbackRequest,
  FeedbackResponse,
} from "../types";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api";

class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function fetchApi<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_URL}${endpoint}`;
  
  const headers = {
    "Content-Type": "application/json",
    ...(options?.headers || {}),
  };

  const response = await fetch(url, { ...options, headers });
  
  if (!response.ok) {
    let errorMessage = "An unknown error occurred.";
    try {
      const errorData = await response.json();
      errorMessage = errorData.detail || JSON.stringify(errorData);
    } catch {
      errorMessage = response.statusText;
    }
    throw new ApiError(response.status, errorMessage);
  }

  return response.json() as Promise<T>;
}

export async function getHealth(): Promise<HealthResponse> {
  const backendUrl = API_URL.replace(/\/api\/?$/, "");
  const response = await fetch(`${backendUrl}/health/`);
  if (!response.ok) {
    throw new ApiError(response.status, "Backend health check failed.");
  }
  return response.json() as Promise<HealthResponse>;
}

export async function getMetadata(): Promise<MetadataResponse> {
  return fetchApi<MetadataResponse>("/model/metadata/");
}

export async function predictCrop(payload: PredictionRequest): Promise<PredictionResponse> {
  return fetchApi<PredictionResponse>("/predict/", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

interface PaginatedResponse<T> {
  count: number;
  next: string | null;
  previous: string | null;
  results: T[];
}

export async function getPredictionHistory(): Promise<PredictionHistoryItem[]> {
  const data = await fetchApi<
    PredictionHistoryItem[] | PaginatedResponse<PredictionHistoryItem>
  >("/predictions/");
  return Array.isArray(data) ? data : data.results;
}

export async function submitFeedback(predictionId: string, payload: FeedbackRequest): Promise<FeedbackResponse> {
  return fetchApi<FeedbackResponse>(`/predictions/${predictionId}/feedback/`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
