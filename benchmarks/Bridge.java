// Line protocol between the Python engine and STAC's original SmartSettlers.
import java.io.*;
import java.util.*;
import originalsmartsettlers.boardlayout.*;

public class Bridge implements GameStateConstants, HexTypeConstants {
    static final PrintStream reply = System.out;
    static final BoardLayout board = new BoardLayout();

    static void geometry() {
        for (int e=0; e<N_EDGES; e++)
            for (int v=0; v<N_VERTICES; v++)
                for (int id : board.neighborVertexEdge[v])
                    if (id==e) reply.print(v+" ");
        for (int h=0; h<19; h++)
            for (int v : board.neighborHexVertex[h]) reply.print(v+" ");
        for (int h=BoardLayout.PORT_START_INDEX; h<BoardLayout.N_TILES; h++)
            for (int v=0; v<N_VERTICES; v++)
                for (int j=0; j<6; j++)
                    if (board.neighborVertexHex[v][j]==h &&
                        ((j+4)%6==board.hextiles[h].orientation ||
                         (j+3)%6==board.hextiles[h].orientation)) reply.print(v+" ");
        reply.println();
    }

    static void decide(Scanner in) {
        int[] s = new int[STATESIZE];
        int p = in.nextInt(), phase = in.nextInt();
        int level = phase==S_ROBBERAT7 ? 1 : 0;
        s[OFS_FSMLEVEL] = level;
        s[OFS_FSMPLAYER] = s[OFS_FSMPLAYER+level] = p;
        s[OFS_FSMSTATE] = S_NORMAL;
        s[OFS_FSMSTATE+level] = phase;
        s[OFS_TURN] = in.nextInt();
        s[OFS_NCARDSGONE] = in.nextInt();
        s[OFS_ROBBERPLACE] = in.nextInt();
        s[OFS_LONGESTROAD_AT] = in.nextInt();
        s[OFS_LARGESTARMY_AT] = in.nextInt();
        s[OFS_LASTVERTEX] = in.nextInt();
        for (int i=0; i<19; i++) {
            HexTile tile=board.hextiles[i];
            tile.subtype = LAND_SHEEP + in.nextInt();
            tile.productionNumber = in.nextInt();
        }
        for (int i=BoardLayout.PORT_START_INDEX; i<BoardLayout.N_TILES; i++)
            board.hextiles[i].subtype = PORT_SHEEP + in.nextInt();
        for (int i=0; i<board.cardSequence.length; i++) board.cardSequence[i]=in.nextInt();
        for (int i=OFS_EDGES; i<s.length; i++) s[i]=in.nextInt();
        if (in.hasNext()) throw new IllegalArgumentException("Unexpected extra state");
        int[] action = new int[ACTIONSIZE];
        board.state = s;
        board.player[p].selectAction(s, action);
        for (int n:action) reply.print(n+" ");
        reply.println();
    }

    public static void main(String[] args) throws Exception {
        System.setOut(new PrintStream(OutputStream.nullOutputStream()));
        board.InitBoard();
        board.isLoggingOn = false;
        geometry();
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in));
        String line;
        while ((line=input.readLine())!=null) decide(new Scanner(line));
    }
}
