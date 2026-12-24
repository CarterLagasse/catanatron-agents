// A production build without an address calls the server that served it.
export const API_URL: string =
  import.meta.env.CTRON_API_URL ||
  (import.meta.env.DEV ? "http://localhost:5001" : "");
