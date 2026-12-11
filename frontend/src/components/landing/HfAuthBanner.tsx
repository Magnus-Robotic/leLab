import React from "react";
import { AlertCircle } from "lucide-react";
import { useHfAuth } from "@/contexts/HfAuthContext";
import HfTokenForm from "./HfTokenForm";

const HfAuthBanner: React.FC = () => {
  const { auth } = useHfAuth();

  if (auth.status === "authenticated" || auth.status === "loading") {
    return null;
  }

  return (
    <div className="bg-amber-950/40 border border-amber-700/60 rounded-lg p-4 mb-6">
      <div className="flex items-start gap-3">
        <AlertCircle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="flex-1 space-y-3 text-amber-100">
          <p className="text-sm font-medium">
            Sign in to Hugging Face to train and upload
          </p>
          <HfTokenForm />
        </div>
      </div>
    </div>
  );
};

export default HfAuthBanner;
