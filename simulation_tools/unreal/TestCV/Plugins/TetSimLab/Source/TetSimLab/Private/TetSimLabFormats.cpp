#include "TetSimLabFormats.h"

#include "Algo/BinarySearch.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/MemoryReader.h"

FString ResolveSimLabPath(const FString& Path)
{
	if (FPaths::IsRelative(Path))
	{
		return FPaths::ConvertRelativePathToFull(FPaths::ProjectDir(), Path);
	}
	return Path;
}

bool FTetMeshData::Load(const FString& Path, FString& OutError)
{
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *ResolveSimLabPath(Path)))
	{
		OutError = FString::Printf(TEXT("cannot read %s"), *Path);
		return false;
	}
	TArray<FString> Tokens;
	Text.ParseIntoArrayWS(Tokens);
	int32 Pos = 0;
	auto Next = [&]() -> const FString& { static const FString Empty; return Pos < Tokens.Num() ? Tokens[Pos++] : Empty; };

	if (Next() != TEXT("TETMESH") || Next() != TEXT("1"))
	{
		OutError = TEXT("missing TETMESH 1 header");
		return false;
	}
	Next(); Next(); // units m

	while (Pos < Tokens.Num())
	{
		const FString Kind = Next();
		if (Kind == TEXT("group"))
		{
			const FString Name = Next();
			const int32 N = FCString::Atoi(*Next());
			TArray<int32>& Group = Groups.Add(Name);
			Group.SetNumUninitialized(N);
			for (int32 i = 0; i < N; ++i) { Group[i] = FCString::Atoi(*Next()); }
			continue;
		}
		const int32 N = FCString::Atoi(*Next());
		if (Kind == TEXT("vertices"))
		{
			Vertices.SetNumUninitialized(N);
			for (FVector& V : Vertices)
			{
				V.X = FCString::Atod(*Next()); V.Y = FCString::Atod(*Next()); V.Z = FCString::Atod(*Next());
			}
		}
		else if (Kind == TEXT("tets"))
		{
			Tets.SetNumUninitialized(N);
			for (FIntVector4& T : Tets)
			{
				for (int32 k = 0; k < 4; ++k) { T[k] = FCString::Atoi(*Next()); }
			}
		}
		else if (Kind == TEXT("surface"))
		{
			Surface.SetNumUninitialized(N);
			for (FIntVector3& F : Surface)
			{
				for (int32 k = 0; k < 3; ++k) { F[k] = FCString::Atoi(*Next()); }
			}
		}
		else
		{
			OutError = FString::Printf(TEXT("unknown section '%s'"), *Kind);
			return false;
		}
	}
	return Vertices.Num() > 0 && Tets.Num() > 0;
}

int32 FTetFrames::FrameAtTime(float Time) const
{
	const int32 Index = Algo::UpperBound(Times, Time) - 1;
	return FMath::Clamp(Index, 0, NumFrames() - 1);
}

bool FTetFrames::Load(const FString& Path, FString& OutError)
{
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *ResolveSimLabPath(Path)))
	{
		OutError = FString::Printf(TEXT("cannot read %s"), *Path);
		return false;
	}
	FMemoryReader Ar(Bytes);
	char Magic[4];
	Ar.Serialize(Magic, 4);
	if (FMemory::Memcmp(Magic, "TPF1", 4) != 0)
	{
		OutError = TEXT("not a TPF1 file");
		return false;
	}
	int32 NumFramesIn = 0;
	Ar << NumVerts << NumFramesIn;
	Times.SetNumUninitialized(NumFramesIn);
	Ar.Serialize(Times.GetData(), sizeof(float) * NumFramesIn);
	Positions.SetNumUninitialized(int64(NumFramesIn) * NumVerts);
	Ar.Serialize(Positions.GetData(), sizeof(FVector3f) * Positions.Num());
	if (Ar.IsError())
	{
		OutError = TEXT("truncated TPF file");
		return false;
	}
	return true;
}

bool FTetFrames::Save(const FString& Path) const
{
	TArray<uint8> Bytes;
	Bytes.Append(reinterpret_cast<const uint8*>("TPF1"), 4);
	int32 Header[2] = { NumVerts, NumFrames() };
	Bytes.Append(reinterpret_cast<const uint8*>(Header), sizeof(Header));
	Bytes.Append(reinterpret_cast<const uint8*>(Times.GetData()), sizeof(float) * Times.Num());
	Bytes.Append(reinterpret_cast<const uint8*>(Positions.GetData()), sizeof(FVector3f) * Positions.Num());
	return FFileHelper::SaveArrayToFile(Bytes, *ResolveSimLabPath(Path));
}
