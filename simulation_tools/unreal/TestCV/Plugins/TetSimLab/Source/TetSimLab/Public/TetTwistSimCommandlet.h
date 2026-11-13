// Headless ChaosFlesh run of a clamped twist scene (e.g. IPC's mat-twist).
//
// Builds a flesh collection from a .tetmesh, drives the two clamp groups with the same
// rigid rotation PolyFEM applies as Dirichlet BCs, steps the real Chaos::Softs::FDeformableSolver
// and records vertex positions to a .tpf for penetration analysis / playback.
//
//   UnrealEditor TestCV.uproject -run=TetTwistSim -Mesh=Sims/mat_twist/out/mesh.tetmesh
//       -Out=Sims/mat_twist/out/ue_gs.tpf -Solver=GS -Collision=1 [-Duration=10 -FrameDt=0.04
//       -Substeps=8 -Iterations=10 -E=20000 -Nu=0.4 -Rho=1000 -Omega=0.4 -Damping=0
//       -CollisionRadius=0.002 -CollisionStiffness=500]

#pragma once

#include "Commandlets/Commandlet.h"
#include "TetTwistSimCommandlet.generated.h"

UCLASS()
class UTetTwistSimCommandlet : public UCommandlet
{
	GENERATED_BODY()

public:
	virtual int32 Main(const FString& Params) override;
};
