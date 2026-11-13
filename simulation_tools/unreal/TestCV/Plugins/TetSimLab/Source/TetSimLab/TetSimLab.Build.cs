using UnrealBuildTool;

public class TetSimLab : ModuleRules
{
	public TetSimLab(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core", "CoreUObject", "Engine",
		});
		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"Chaos", "ChaosFlesh", "ChaosFleshNodes",
		});
	}
}
