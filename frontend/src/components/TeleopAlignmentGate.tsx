import React, { useState } from "react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";

interface TeleopAlignmentGateProps {
  open: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

const TeleopAlignmentGate: React.FC<TeleopAlignmentGateProps> = ({
  open,
  onConfirm,
  onCancel,
}) => {
  const [aligned, setAligned] = useState(false);

  const handleOpenChange = (next: boolean) => {
    if (!next) {
      setAligned(false);
      onCancel();
    }
  };

  const confirmIfAligned = () => {
    if (!aligned) return;
    setAligned(false);
    onConfirm();
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent
        className="bg-gray-900 border-gray-800 text-white"
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            confirmIfAligned();
          }
        }}
      >
        <DialogHeader>
          <DialogTitle>
            Align the leader and the follower before teleoperation
          </DialogTitle>
          <DialogDescription className="text-gray-300 space-y-2">
            <span className="block">
              Before you start tele-operating Magnus Lab, make sure the leader
              and the follower are aligned to the same position.
            </span>
            <span className="block">
              If they are far apart the follower jerks into position and can
              be damaged.
            </span>
          </DialogDescription>
        </DialogHeader>
        <label
          htmlFor="teleop-alignment"
          className="flex items-start gap-3 text-sm text-gray-100 cursor-pointer"
        >
          <Checkbox
            id="teleop-alignment"
            checked={aligned}
            onCheckedChange={(value) => setAligned(value === true)}
            className="mt-0.5 border-gray-400"
          />
          The leader and follower arms are in the same position
        </label>
        <DialogFooter className="flex gap-2 justify-end">
          <Button
            type="button"
            variant="outline"
            className="border-gray-600 text-gray-300"
            onClick={() => handleOpenChange(false)}
          >
            Cancel
          </Button>
          <Button
            type="button"
            className="bg-yellow-500 hover:bg-yellow-600 text-white"
            disabled={!aligned}
            onClick={confirmIfAligned}
          >
            Start teleoperation
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};

export default TeleopAlignmentGate;
