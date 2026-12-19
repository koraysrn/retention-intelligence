import { useState } from "react";
import type { FormEvent } from "react";
import { errorMessage, isUnauthorized, sendChat } from "../api";
import type { ChatMessage } from "../types";

const INITIAL_MESSAGES: ChatMessage[] = [
  {
    role: "bot",
    text:
      "Hello, I'm your retention analytics assistant.\n\n• Explain churn risk and its drivers\n• Recommend win-back campaigns\n• Interpret the metrics on this dashboard",
  },
];

export function useChat(customerId: string | null, onUnauthorized: () => void) {
  const [messages, setMessages] = useState<ChatMessage[]>(INITIAL_MESSAGES);
  const [chatInput, setChatInput] = useState("");
  const [typing, setTyping] = useState(false);

  const submitChat = async (e: FormEvent) => {
    e.preventDefault();
    const text = chatInput.trim();
    if (!text) return;
    setMessages((prev) => [...prev, { role: "user", text }]);
    setChatInput("");
    setTyping(true);
    try {
      const res = await sendChat(text, customerId);
      setMessages((prev) => [...prev, { role: "bot", text: res.reply }]);
    } catch (err) {
      if (isUnauthorized(err)) onUnauthorized();
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text: errorMessage(err, "Something went wrong, please try again."),
        },
      ]);
    } finally {
      setTyping(false);
    }
  };

  const sendSuggestion = (text: string) => {
    setChatInput("");
    setMessages((prev) => [...prev, { role: "user", text }]);
    setTyping(true);
    sendChat(text, customerId)
      .then((res) => setMessages((prev) => [...prev, { role: "bot", text: res.reply }]))
      .catch((err) => {
        if (isUnauthorized(err)) onUnauthorized();
        setMessages((prev) => [
          ...prev,
          {
            role: "bot",
            text: errorMessage(err, "Something went wrong, please try again."),
          },
        ]);
      })
      .finally(() => setTyping(false));
  };

  const clearChat = () =>
    setMessages([{ role: "bot", text: "Conversation cleared. How can I help you?" }]);

  return {
    messages,
    chatInput,
    setChatInput,
    typing,
    submitChat,
    sendSuggestion,
    clearChat,
  };
}
