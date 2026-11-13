// Readers/writers for the simlab interchange formats (see simulation_tools/simlab/meshio_formats.py). Positions are in meters.

#pragma once

#include "CoreMinimal.h"

struct TETSIMLAB_API FTetMeshData
{
	TArray<FVector> Vertices;
	TArray<FIntVector4> Tets;
	TArray<FIntVector3> Surface;
	TMap<FString, TArray<int32>> Groups;

	bool Load(const FString& Path, FString& OutError);
};

struct TETSIMLAB_API FTetFrames
{
	int32 NumVerts = 0;
	TArray<float> Times;
	TArray<FVector3f> Positions; // NumFrames * NumVerts

	int32 NumFrames() const { return Times.Num(); }
	const FVector3f* Frame(int32 Index) const { return Positions.GetData() + int64(Index) * NumVerts; }
	int32 FrameAtTime(float Time) const;

	bool Load(const FString& Path, FString& OutError);
	bool Save(const FString& Path) const;
};

// Resolves paths relative to the project directory.
TETSIMLAB_API FString ResolveSimLabPath(const FString& Path);

// Reads "-Key=value" from a commandlet parameter string, falling back to Default.
template <typename T>
T SimLabParam(const FString& Params, const TCHAR* Key, T Default)
{
	T Value = Default;
	FParse::Value(*Params, Key, Value);
	return Value;
}
