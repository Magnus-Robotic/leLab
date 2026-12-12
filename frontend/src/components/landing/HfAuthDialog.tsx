import React from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useHfAuth } from "@/contexts/HfAuthContext";
import HfTokenForm from "./HfTokenForm";

interface HfAuthDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

const HfAuthDialog: React.FC<HfAuthDialogProps> = ({ open, onOpenChange }) => {
  const { auth } = useHfAuth();

  if (auth.status === "authenticated" && !open) {
    return null;
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="bg-gray-900 border-gray-800 text-white">
        <DialogHeader>
          <DialogTitle className="text-amber-200">Connect Hugging Face</DialogTitle>
          <DialogDescription className="text-gray-400">
            Hugging Face stores your robot recordings online so you can train with them. It takes about a minute,
            once per computer.
          </DialogDescription>
        </DialogHeader>
        <div className="text-gray-200">
          <HfTokenForm onSaved={() => onOpenChange(false)} />
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default HfAuthDialog;
