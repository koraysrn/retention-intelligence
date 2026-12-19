import { useState } from "react";
import type { FormEvent } from "react";
import { errorMessage, getCustomer, isUnauthorized } from "../api";
import type { CustomerProfile } from "../types";

export function useCustomerProfile(onUnauthorized: () => void) {
  const [customer, setCustomer] = useState<CustomerProfile | null>(null);
  const [customerInput, setCustomerInput] = useState("");
  const [customerError, setCustomerError] = useState("");
  const [loadingCustomer, setLoadingCustomer] = useState(false);

  const analyzeCustomer = async (e: FormEvent) => {
    e.preventDefault();
    const id = customerInput.trim();
    if (!id) {
      setCustomerError("Please enter a customer ID.");
      setCustomer(null);
      return;
    }
    setLoadingCustomer(true);
    setCustomerError("");
    try {
      const profile = await getCustomer(id);
      setCustomer(profile);
    } catch (err) {
      setCustomer(null);
      if (isUnauthorized(err)) onUnauthorized();
      setCustomerError(errorMessage(err, "Customer not found or an error occurred."));
    } finally {
      setLoadingCustomer(false);
    }
  };

  return {
    customer,
    setCustomer,
    customerInput,
    setCustomerInput,
    customerError,
    loadingCustomer,
    analyzeCustomer,
  };
}
