#include "TetTwistSimCommandlet.h"

#include "Chaos/Deformable/ChaosDeformableSolver.h"
#include "Chaos/Deformable/ChaosDeformableSolverProxy.h"
#include "Chaos/PBDCollisionSpringConstraints.h"
#include "Chaos/PBDEvolution.h"
#include "Chaos/PBDTriangleMeshCollisions.h"
#include "Chaos/PBDTriangleMeshIntersections.h"
#include "Chaos/TriangleMesh.h"
#include "ChaosFlesh/FleshCollection.h"
#include "Dataflow/ChaosFleshNodesUtility.h"
#include "GeometryCollection/Facades/CollectionVertexBoneWeightsFacade.h"
#include "HAL/PlatformTime.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "TetSimLabFormats.h"

DEFINE_LOG_CATEGORY_STATIC(LogTetTwistSim, Log, All);

using namespace Chaos;
using namespace Chaos::Softs;

int32 UTetTwistSimCommandlet::Main(const FString& Params)
{
	const FString MeshPath = SimLabParam<FString>(Params, TEXT("Mesh="), TEXT("Sims/mat_twist/out/mesh.tetmesh"));
	const FString OutPath = SimLabParam<FString>(Params, TEXT("Out="), TEXT("Sims/mat_twist/out/ue.tpf"));
	const FString SolverName = SimLabParam<FString>(Params, TEXT("Solver="), TEXT("GS"));
	const bool bCollision = SimLabParam<int32>(Params, TEXT("Collision="), 1) != 0;
	const float Duration = SimLabParam<float>(Params, TEXT("Duration="), 10.f);
	const float FrameDt = SimLabParam<float>(Params, TEXT("FrameDt="), 0.04f);
	const int32 Substeps = SimLabParam<int32>(Params, TEXT("Substeps="), 8);
	const int32 Iterations = SimLabParam<int32>(Params, TEXT("Iterations="), 10);
	// Inputs are SI. The solver runs in UnitScale * meters (default 100 = Unreal centimeters, which is what Chaos is tuned for):
	// lengths scale by S, Young's modulus (kg/(m s^2)) by 1/S, density by 1/S^3; masses and spring stiffnesses (kg/s^2) are unchanged.
	const float S = SimLabParam<float>(Params, TEXT("UnitScale="), 100.f);
	const float YoungsModulus = SimLabParam<float>(Params, TEXT("E="), 20000.f) / S;
	const float Nu = SimLabParam<float>(Params, TEXT("Nu="), 0.4f);
	const float Rho = SimLabParam<float>(Params, TEXT("Rho="), 1000.f) / (S * S * S);
	const float Omega = SimLabParam<float>(Params, TEXT("Omega="), 0.4f); // clamp angular speed in units of pi rad/s
	const float Damping = SimLabParam<float>(Params, TEXT("Damping="), 0.f);
	const float CollisionRadius = SimLabParam<float>(Params, TEXT("CollisionRadius="), 0.002f) * S;
	const float CollisionStiffness = SimLabParam<float>(Params, TEXT("CollisionStiffness="), 500.f);
	const int32 TwistAxis = SimLabParam<int32>(Params, TEXT("Axis="), 0);
	const bool bGaussSeidel = SolverName.Equals(TEXT("GS"), ESearchCase::IgnoreCase);
	const bool bClothCollision = SimLabParam<int32>(Params, TEXT("ClothCollision="), 0) != 0;
	const float ClothThickness = SimLabParam<float>(Params, TEXT("ClothThickness="), 0.002f) * S; // per particle (input in meters)
	const float ClothStiffness = SimLabParam<float>(Params, TEXT("ClothStiffness="), 1.f);    // PBD stiffness [0,1]
	const float ClothFriction = SimLabParam<float>(Params, TEXT("ClothFriction="), 0.f);
	const bool bClothGIA = SimLabParam<int32>(Params, TEXT("GIA="), 1) != 0;
	const bool bClothContour = SimLabParam<int32>(Params, TEXT("Contour="), 1) != 0;
	const int32 ClothContourPostSteps = SimLabParam<int32>(Params, TEXT("ContourPostSteps="), 2);
	const bool bClothRestExclusion = SimLabParam<int32>(Params, TEXT("ClothRestExclusion="), 1) != 0;

	FTetMeshData Mesh;
	FString Error;
	if (!Mesh.Load(MeshPath, Error))
	{
		UE_LOG(LogTetTwistSim, Error, TEXT("Failed to load mesh: %s"), *Error);
		return 1;
	}
	for (FVector& V : Mesh.Vertices) { V *= S; }
	const int32 NumVerts = Mesh.Vertices.Num();

	// Rest collection: same construction path as the ChaosFlesh CreateTetrahedron dataflow node.
	TArray<FIntVector3> Surface = UE::Dataflow::GetSurfaceTriangles(Mesh.Tets, false);
	TSharedPtr<FFleshCollection> Rest(FFleshCollection::NewFleshCollection(Mesh.Vertices, Surface, Mesh.Tets));

	// Per-vertex material attributes, as SetFleshDefaultProperties would author them.
	// Mass is lumped from tet volumes; "Incompressibility" is read by the solver as Poisson's ratio.
	TManagedArray<float>& Mass = Rest->ModifyAttribute<float>(FFleshCollection::MassAttribute, FGeometryCollection::VerticesGroup);
	Mass.Fill(0.f);
	for (const FIntVector4& T : Mesh.Tets)
	{
		const FVector& A = Mesh.Vertices[T[0]];
		const double Volume = FMath::Abs(FVector::DotProduct(FVector::CrossProduct(Mesh.Vertices[T[1]] - A, Mesh.Vertices[T[2]] - A), Mesh.Vertices[T[3]] - A)) / 6.0;
		for (int32 k = 0; k < 4; ++k) { Mass[T[k]] += float(Rho * Volume / 4.0); }
	}
	Rest->AddAttribute<float>("Stiffness", FGeometryCollection::VerticesGroup).Fill(YoungsModulus);
	Rest->AddAttribute<float>("Damping", FGeometryCollection::VerticesGroup).Fill(Damping);
	Rest->AddAttribute<float>("Incompressibility", FGeometryCollection::VerticesGroup).Fill(Nu);
	Rest->AddAttribute<float>("Inflation", FGeometryCollection::VerticesGroup).Fill(1.f);

	// Clamped ends become kinematic particles rotating rigidly about the twist axis, matching PolyFEM's Dirichlet BCs.
	// -OmegaPos / -OmegaNeg give each clamp's angular velocity in rad/s (0 = held fixed); the default is the IPC
	// mat-twist program: clampPos (IPC surface id 1) at -Omega*pi, clampNeg (id 3) at +Omega*pi.
	const float OmegaPos = SimLabParam<float>(Params, TEXT("OmegaPos="), -Omega * PI);
	const float OmegaNeg = SimLabParam<float>(Params, TEXT("OmegaNeg="), Omega * PI);
	TArray<float> ClampRate;
	ClampRate.Init(0.f, NumVerts);
	TArray<int32> KinematicVerts;
	for (const TPair<FString, float>& Group : { TPair<FString, float>(TEXT("clampPos"), OmegaPos), TPair<FString, float>(TEXT("clampNeg"), OmegaNeg) })
	{
		if (const TArray<int32>* Indices = Mesh.Groups.Find(Group.Key))
		{
			for (int32 Index : *Indices) { ClampRate[Index] = Group.Value; }
			KinematicVerts.Append(*Indices);
		}
	}
	{
		GeometryCollection::Facades::FVertexBoneWeightsFacade Weights(*Rest);
		Weights.DefineSchema();
		Weights.SetVertexArrayKinematic(KinematicVerts);
	}

	FManagedArrayCollection Dynamic;
	Dynamic.AddElements(NumVerts, FGeometryCollection::VerticesGroup);
	TManagedArray<FVector3f>& DynamicVertex = Dynamic.AddAttribute<FVector3f>("Vertex", FGeometryCollection::VerticesGroup);
	for (int32 i = 0; i < NumVerts; ++i) { DynamicVertex[i] = FVector3f(Mesh.Vertices[i]); }

	FDeformableSolverProperties Props;
	Props.NumSolverSubSteps = Substeps;
	Props.NumSolverIterations = Iterations;
	Props.FixTimeStep = false;
	Props.bEnableKinematics = true;
	Props.bUseFloor = false;
	Props.bEnableGravity = false; // IPC scene has rhs = 0
	Props.bEnableCorotatedConstraints = !bGaussSeidel;
	Props.bUseGaussSeidelConstraints = bGaussSeidel;
	Props.bUseGSNeohookean = bGaussSeidel && SimLabParam<int32>(Params, TEXT("Neohookean="), 1) != 0;
	Props.bDoSpringCollision = bGaussSeidel && bCollision; // ChaosFlesh only self-collides on the GS path
	Props.bDoInComponentSpringCollision = true;
	Props.SpringCollisionSearchRadius = CollisionRadius;
	Props.SpringCollisionStiffness = CollisionStiffness;
	if (bCollision && !bGaussSeidel)
	{
		UE_LOG(LogTetTwistSim, Warning, TEXT("ChaosFlesh XPBD path has no self-collision; -Collision ignored."));
	}

	TUniquePtr<FDeformableSolver> Solver(new FDeformableSolver(Props));
	FDeformableSolver::FGameThreadAccess GameThread(Solver.Get(), FGameThreadAccessor());
	FDeformableSolver::FPhysicsThreadAccess PhysicsThread(Solver.Get(), FPhysicsThreadAccessor());

	const TArray<FVector>& RestPositions = Mesh.Vertices;
	FVector Axis = FVector::ZeroVector;
	Axis[FMath::Clamp(TwistAxis, 0, 2)] = 1.0;
	PhysicsThread.GetEvolution()->SetKinematicUpdateFunction(
		[&](FSolverParticles& Particles, const FSolverReal, const FSolverReal Time, const int32 Index)
		{
			const float Angle = ClampRate[Index] * Time;
			const FVector3f X(FQuat(Axis, Angle).RotateVector(RestPositions[Index]));
			Particles.SetX(Index, X);
			Particles.PAndInvM(Index).P = X;
		});

	auto PushInput = [&](int32 Frame)
	{
		FDeformableDataMap Inputs;
		Inputs.Add(this, FDataMapValue(new FFleshThreadingProxy::FFleshInputBuffer(
			FManagedArrayCollection(), FTransform::Identity, FTransform::Identity, INDEX_NONE,
			/*bEnableGravity*/ false, /*Stiffness*/ 1.f, /*Damping*/ Damping, /*Mass*/ 1.f,
			/*Incompressibility*/ 1.f, /*Inflation*/ 1.f, this)));
		GameThread.PushInputPackage(Frame, MoveTemp(Inputs));
	};

	TSharedRef<const FManagedArrayCollection> RestRef = StaticCastSharedRef<const FManagedArrayCollection>(Rest.ToSharedRef());
	GameThread.AddProxy(new FFleshThreadingProxy(this, FTransform::Identity, FTransform::Identity, ChaosDeformableSimSpace::World, RestRef, Dynamic));
	PushInput(0);
	PhysicsThread.UpdateProxyInputPackages();
	PhysicsThread.InitializeSimulationObjects();

	FSolverParticles& Particles = PhysicsThread.GetEvolution()->Particles();
	if (int32(Particles.Size()) != NumVerts)
	{
		UE_LOG(LogTetTwistSim, Error, TEXT("Solver has %d particles, mesh has %d"), Particles.Size(), NumVerts);
		return 1;
	}
	int32 NumKinematic = 0;
	for (int32 i = 0; i < NumVerts; ++i) { NumKinematic += Particles.InvM(i) == 0.f; }
	UE_LOG(LogTetTwistSim, Display, TEXT("verts=%d tets=%d kinematic=%d (expected %d) solver=%s collision=%d substeps=%d iterations=%d"),
		NumVerts, Mesh.Tets.Num(), NumKinematic, KinematicVerts.Num(), *SolverName, Props.bDoSpringCollision, Substeps, Iterations);

	// Optional: Chaos Cloth's self-collision stack on the tet surface, wired the way FClothConstraints does it:
	// proximity springs + global intersection analysis (GIA) + contour minimization to untangle crossings.
	FTriangleMesh SurfaceMesh;
	TUniquePtr<FPBDTriangleMeshCollisions> ClothCollisionInit;
	TUniquePtr<FPBDCollisionSpringConstraints> ClothSprings;
	TUniquePtr<FPBDTriangleMeshIntersections> ClothIntersections;
	TArray<FSolverVec3> ClothRestPositions;
	int64 ClothSpringCount = 0, ClothContourCount = 0, ClothInitCount = 0, ClothLogged = 0;
	if (bClothCollision)
	{
		TArray<TVec3<int32>> SurfaceElements;
		for (const FIntVector3& F : Surface) { SurfaceElements.Emplace(F[0], F[1], F[2]); }
		SurfaceMesh.Init(MoveTemp(SurfaceElements));
		for (const FVector& V : Mesh.Vertices) { ClothRestPositions.Emplace(V); }

		ClothCollisionInit = MakeUnique<FPBDTriangleMeshCollisions>(0, NumVerts, SurfaceMesh, bClothGIA, bClothContour);
		ClothSprings = MakeUnique<FPBDCollisionSpringConstraints>(0, NumVerts, SurfaceMesh, bClothRestExclusion ? &ClothRestPositions : nullptr,
			TSet<TVec2<int32>>(), ClothThickness, ClothStiffness, ClothFriction);
		ClothIntersections = MakeUnique<FPBDTriangleMeshIntersections>(0, NumVerts, SurfaceMesh);

		FPBDEvolution& Evolution = *PhysicsThread.GetEvolution();
		const int32 InitIndex = Evolution.AddConstraintInitRange(1, true);
		Evolution.ConstraintInits()[InitIndex] = [&](FSolverParticles& InParticles, const FSolverReal Dt)
		{
			ClothCollisionInit->Init(InParticles, ClothSprings->GetThicknessWeighted());
			ClothIntersections->Apply(InParticles, ClothCollisionInit->GetContourMinimizationIntersections(), Dt);
			ClothSprings->Init(InParticles, Dt, ClothCollisionInit->GetCollidableSubMesh(), ClothCollisionInit->GetDynamicSpatialHash(),
				ClothCollisionInit->GetKinematicColliderSpatialHash(), ClothCollisionInit->GetVertexGIAColors(), ClothCollisionInit->GetTriangleGIAColors());
			ClothSpringCount += ClothSprings->GetConstraints().Num();
			ClothContourCount += ClothCollisionInit->GetContourMinimizationIntersections().Num();
			if (ClothInitCount % 200 == 0 || (ClothSprings->GetConstraints().Num() > 0 && ClothLogged++ < 40))
			{
				UE_LOG(LogTetTwistSim, Display, TEXT("[cloth collision] init #%lld (t=%.3f): dynamic tris=%d dynamic verts=%d springs=%d contours=%d"),
					ClothInitCount, PhysicsThread.GetEvolution()->GetTime(), ClothCollisionInit->GetCollidableSubMesh().GetDynamicSubMesh().GetNumElements(),
					ClothCollisionInit->GetCollidableSubMesh().GetDynamicVertices().Num(), ClothSprings->GetConstraints().Num(),
					ClothCollisionInit->GetContourMinimizationIntersections().Num());
			}
			++ClothInitCount;
		};
		const int32 RuleIndex = Evolution.AddPostCollisionConstraintRuleRange(1, true);
		Evolution.PostCollisionConstraintRules()[RuleIndex] = [&](FSolverParticles& InParticles, const FSolverReal Dt)
		{
			ClothSprings->Apply(InParticles, Dt);
		};
		const int32 PostIndex = Evolution.AddConstraintPostprocessingsRange(1, true);
		Evolution.ConstraintPostprocessings()[PostIndex] = [&](FSolverParticles& InParticles, const FSolverReal Dt)
		{
			for (int32 Step = 0; Step < ClothContourPostSteps; ++Step)
			{
				ClothCollisionInit->PostStepInit(InParticles);
				ClothIntersections->Apply(InParticles, ClothCollisionInit->GetPostStepContourMinimizationIntersections(), Dt);
			}
		};
		UE_LOG(LogTetTwistSim, Display, TEXT("cloth self-collision: thickness=%g stiffness=%g GIA=%d contour=%d post-steps=%d"),
			ClothThickness, ClothStiffness, bClothGIA, bClothContour, ClothContourPostSteps);
	}

	FTetFrames Frames;
	Frames.NumVerts = NumVerts;
	auto Record = [&](float Time)
	{
		Frames.Times.Add(Time);
		for (int32 i = 0; i < NumVerts; ++i) { Frames.Positions.Add(FVector3f(Particles.GetX(i)) / S); }
	};
	Record(0.f);

	const int32 NumFrames = FMath::RoundToInt(Duration / FrameDt);
	const double StartSeconds = FPlatformTime::Seconds();
	bool bExploded = false;
	for (int32 Frame = 1; Frame <= NumFrames && !bExploded; ++Frame)
	{
		PushInput(Frame);
		PhysicsThread.Simulate(FrameDt);
		while (GameThread.PullOutputPackage()) {}

		Record(Frame * FrameDt);
		for (int32 i = 0; i < NumVerts; ++i)
		{
			if (Particles.GetX(i).ContainsNaN())
			{
				UE_LOG(LogTetTwistSim, Error, TEXT("NaN at frame %d (t=%.3f); stopping."), Frame, Frame * FrameDt);
				bExploded = true;
				break;
			}
		}
		if (Frame % 25 == 0)
		{
			UE_LOG(LogTetTwistSim, Display, TEXT("frame %d/%d  t=%.2f  %.1f ms/frame"), Frame, NumFrames, Frame * FrameDt,
				1000.0 * (FPlatformTime::Seconds() - StartSeconds) / Frame);
		}
	}
	const double WallSeconds = FPlatformTime::Seconds() - StartSeconds;

	if (!Frames.Save(OutPath))
	{
		UE_LOG(LogTetTwistSim, Error, TEXT("Failed to write %s"), *OutPath);
		return 1;
	}
	const FString Meta = FString::Printf(
		TEXT("{\n  \"solver\": \"%s\", \"collision\": %s, \"substeps\": %d, \"iterations\": %d,\n")
		TEXT("  \"unit_scale\": %g, \"E\": %g, \"nu\": %g, \"rho\": %g, \"omega_pos\": %g, \"omega_neg\": %g, \"damping\": %g,\n")
		TEXT("  \"collision_radius\": %g, \"collision_stiffness\": %g,\n")
		TEXT("  \"cloth_collision\": %s, \"cloth_thickness\": %g, \"cloth_stiffness\": %g, \"gia\": %s, \"contour\": %s, \"contour_post_steps\": %d,\n")
		TEXT("  \"cloth_springs_per_substep\": %.1f, \"cloth_contours_per_substep\": %.2f,\n")
		TEXT("  \"frame_dt\": %g, \"frames\": %d, \"exploded\": %s, \"wall_seconds\": %.3f\n}\n"),
		*SolverName, Props.bDoSpringCollision ? TEXT("true") : TEXT("false"), Substeps, Iterations,
		S, YoungsModulus * S, Nu, Rho * S * S * S, OmegaPos, OmegaNeg, Damping, CollisionRadius / S, CollisionStiffness,
		bClothCollision ? TEXT("true") : TEXT("false"), ClothThickness / S, ClothStiffness,
		bClothGIA ? TEXT("true") : TEXT("false"), bClothContour ? TEXT("true") : TEXT("false"), ClothContourPostSteps,
		ClothInitCount ? double(ClothSpringCount) / ClothInitCount : 0.0, ClothInitCount ? double(ClothContourCount) / ClothInitCount : 0.0,
		FrameDt, Frames.NumFrames(), bExploded ? TEXT("true") : TEXT("false"), WallSeconds);
	FFileHelper::SaveStringToFile(Meta, *(FPaths::ChangeExtension(ResolveSimLabPath(OutPath), TEXT("json"))));

	UE_LOG(LogTetTwistSim, Display, TEXT("Wrote %d frames to %s in %.1fs"), Frames.NumFrames(), *OutPath, WallSeconds);
	return 0;
}
