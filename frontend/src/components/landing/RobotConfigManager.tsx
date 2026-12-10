import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useApi } from "@/contexts/ApiContext";
import { useToast } from "@/hooks/use-toast";
import { RobotRecord } from "@/hooks/useRobots";
import TeleopAlignmentGate from "@/components/TeleopAlignmentGate";
import {
  hasConfirmedTeleopAlignment,
  rememberTeleopAlignment,
} from "@/lib/teleopAlignmentSession";
import RobotTile from "./RobotTile";

interface RobotConfigManagerProps {
  selectedName: string | null;
  selectedRecord: RobotRecord | null;
  availableNames: string[];
  isLoading: boolean;
  selectRobot: (name: string) => void;
  createRobot: (name: string) => Promise<boolean>;
  deleteRobot: (name: string) => Promise<boolean>;
}

const RobotConfigManager: React.FC<RobotConfigManagerProps> = ({
  selectedName,
  selectedRecord,
  availableNames,
  isLoading,
  selectRobot,
  createRobot,
  deleteRobot,
}) => {
  const navigate = useNavigate();
  const { baseUrl, fetchWithHeaders } = useApi();
  const { toast } = useToast();
  const [pendingTeleopRobot, setPendingTeleopRobot] =
    useState<RobotRecord | null>(null);

  const handleConfigure = (name: string) => {
    navigate("/calibration", { state: { robot_name: name } });
  };

  const startTeleop = async (robot: RobotRecord) => {
    try {
      const res = await fetchWithHeaders(`${baseUrl}/move-arm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          leader_port: robot.leader_port,
          follower_port: robot.follower_port,
          leader_config: robot.leader_config,
          follower_config: robot.follower_config,
        }),
      });
      const data = await res.json();
      // The backend returns HTTP 200 with `{ success: false }` for logical
      // failures (arm not connected, already active), so gate on `data.success`
      // — not just `res.ok` — or we'd navigate to an empty teleop screen.
      if (res.ok && data.success) {
        toast({
          title: "Teleoperation Started",
          description: data.message || `Started teleoperation for ${robot.name}.`,
        });
        navigate("/teleoperation");
      } else {
        toast({
          title: "Error Starting Teleoperation",
          description: data.message || "Failed to start.",
          variant: "destructive",
        });
      }
    } catch (e) {
      toast({
        title: "Connection Error",
        description: "Could not connect to the backend server.",
        variant: "destructive",
      });
    }
  };

  const handleTeleop = async (robot: RobotRecord) => {
    if (!hasConfirmedTeleopAlignment(robot.name)) {
      setPendingTeleopRobot(robot);
      return;
    }
    await startTeleop(robot);
  };

  return (
    <>
      <RobotTile
        robot={selectedRecord}
        selectedName={selectedName}
        availableNames={availableNames}
        isLoading={isLoading}
        onSelect={selectRobot}
        onCreateNew={createRobot}
        onConfigure={handleConfigure}
        onTeleop={handleTeleop}
        onDelete={deleteRobot}
      />
      <TeleopAlignmentGate
        open={pendingTeleopRobot !== null}
        onCancel={() => setPendingTeleopRobot(null)}
        onConfirm={() => {
          const robot = pendingTeleopRobot;
          if (!robot) return;
          rememberTeleopAlignment(robot.name);
          setPendingTeleopRobot(null);
          void startTeleop(robot);
        }}
      />
    </>
  );
};

export default RobotConfigManager;
