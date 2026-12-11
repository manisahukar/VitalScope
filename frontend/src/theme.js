export function getChartPalette(theme) {
  if (theme === "dark") {
    return {
      grid: "#30443D",
      axis: "#F1F5F3",
      axisSecondary: "#A8B8B1",
      tooltipStyle: {
        backgroundColor: "#142521",
        borderColor: "#30443D",
        borderRadius: 10,
        color: "#F1F5F3",
        fontSize: 12.5,
      },
      tooltipLabelStyle: { color: "#F1F5F3", fontWeight: 600 },
      primaryBar: "#2DD4A8",
      accentBar: "#159B78",
      softBar: "#6EE7B7",
      mutedBar: "#8BA39B",
      amberBar: "#F59E0B",
      areaStroke: "#2DD4A8",
      areaStop: "#159B78",
    };
  }

  return {
    grid: "#DCEFE7",
    axis: "#18332D",
    axisSecondary: "#3B5B53",
    tooltipStyle: {
      backgroundColor: "#FFFFFF",
      borderColor: "#9ED6C1",
      borderRadius: 10,
      color: "#18332D",
      fontSize: 12.5,
    },
    tooltipLabelStyle: { color: "#123C35", fontWeight: 600 },
    primaryBar: "#123C35",
    accentBar: "#159B78",
    softBar: "#46B89A",
    mutedBar: "#56766E",
    amberBar: "#D97706",
    areaStroke: "#123C35",
    areaStop: "#159B78",
  };
}
